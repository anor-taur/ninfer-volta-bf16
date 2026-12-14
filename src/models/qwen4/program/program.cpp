#include "models/qwen4/program/internal.h"
#include "core/startup.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace ninfer::models::qwen4::detail {
namespace {
bool same_member(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}

void check_selectors(context::StateSelectors offsets, const StateImageStorage& storage) {
    (void)storage.image(offsets.source);
    (void)storage.image(offsets.destination);
}

void check_table(context::TableRow row, std::uint32_t pool, const QsaCache& cache) {
    if (!row.valid() || row.pool_id != pool ||
        row.index >= static_cast<std::uint32_t>(cache.tables().row_count()))
        throw std::invalid_argument("Qwen4 table row exceeds its local pool");
}
} // namespace

RankProgramImpl::RankProgramImpl(const execution::Parameters& p, ExecutionPlan plan,
                                 DeviceContext& d, const StartupObserver& observer,
                                 ParallelBinding binding)
    : parameters(p), device(d), cuda(d.execution_view()),
      resources(p, std::move(plan), d, observer), ple_driver(p, resources, d), draft_copied(d),
      draft_output(resources.plan.pinned_draft_bytes),
      lookup_draft_staging(resources.plan.pinned_lookup_bytes), shape(resources.plan.shape),
      prefill_timer(d), gpu_timer(d, shape.gpu_timing), compute_done(d), context_done(d),
      bindings(shape.max_concurrency), mtp_rows(shape.max_concurrency) {
    if (binding.group) parallel.emplace(binding);
    if (parameters.profile->local.size != (parallel ? parallel->size() : 1))
        throw std::logic_error("Qwen4 Program communication differs from its weight partition");
#if NINFER_TARGET_V100
    if (resources.has_replay() && parameters.draft) {
        const auto max_rows         = static_cast<std::size_t>(shape.max_concurrency);
        const std::size_t off_bytes = max_rows * sizeof(std::int64_t);
        const std::size_t col_bytes = max_rows * sizeof(std::int32_t);
        const auto align64          = [](std::size_t n) { return (n + 63U) & ~std::size_t(63U); };
        gdn_fold_dst_offset_        = align64(off_bytes);
        gdn_fold_col_offset_        = align64(gdn_fold_dst_offset_ + off_bytes);
        const std::size_t total     = gdn_fold_col_offset_ + align64(col_bytes);
        gdn_fold_meta_              = DeviceBuffer(device.device(), total);
        gdn_fold_host_meta_         = PinnedHostBuffer(total);
        std::memset(gdn_fold_host_meta_.data(), 0, total);
        auto* base                  = static_cast<std::byte*>(gdn_fold_meta_.data());
        gdn_fold_source_offsets_    = Tensor({base, off_bytes, device.device()}, DType::I64,
                                             {static_cast<std::int32_t>(max_rows)});
        gdn_fold_destination_offsets_ =
            Tensor({base + gdn_fold_dst_offset_, off_bytes, device.device()}, DType::I64,
                   {static_cast<std::int32_t>(max_rows)});
        gdn_fold_accepted_columns_ =
            Tensor({base + gdn_fold_col_offset_, col_bytes, device.device()}, DType::I32,
                   {static_cast<std::int32_t>(max_rows)});
        try {
            device.bind_to_current_thread();
            int least = 0, greatest = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            CUDA_CHECK(
                cudaStreamCreateWithPriority(&gdn_fold_stream_, cudaStreamNonBlocking, least));
            CUDA_CHECK(cudaEventCreateWithFlags(&gdn_fold_ready_, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&gdn_fold_done_, cudaEventDisableTiming));
        } catch (...) {
            device.bind_to_current_thread_noexcept();
            if (gdn_fold_done_) (void)cudaEventDestroy(gdn_fold_done_);
            if (gdn_fold_ready_) (void)cudaEventDestroy(gdn_fold_ready_);
            if (gdn_fold_stream_) (void)cudaStreamDestroy(gdn_fold_stream_);
            gdn_fold_done_   = nullptr;
            gdn_fold_ready_  = nullptr;
            gdn_fold_stream_ = nullptr;
            throw;
        }
    }
#endif
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
#if NINFER_TARGET_V100
        device.bind_to_current_thread_noexcept();
        if (gdn_fold_stream_) (void)cudaStreamSynchronize(gdn_fold_stream_);
#endif
    }
    graphs.reset();
#if NINFER_TARGET_V100
    device.bind_to_current_thread_noexcept();
    if (gdn_fold_done_) (void)cudaEventDestroy(gdn_fold_done_);
    if (gdn_fold_ready_) (void)cudaEventDestroy(gdn_fold_ready_);
    if (gdn_fold_stream_) (void)cudaStreamDestroy(gdn_fold_stream_);
#endif
    for (auto& resident : bindings)
        if (resident) retire_vision(*resident);
}

#if NINFER_TARGET_V100
void RankProgramImpl::wait_gdn_fold(cudaStream_t stream, bool clear_pending) {
    if (!gdn_fold_pending_) return;
    CUDA_CHECK(cudaStreamWaitEvent(stream, gdn_fold_done_, 0));
    if (clear_pending) gdn_fold_pending_ = false;
}
#endif

ResidentBinding& RankProgramImpl::binding(runtime::ResidencyId residency) {
    if (residency.lane.value >= shape.max_concurrency)
        throw std::logic_error("Qwen4 residency lane is not available");
    auto& resident = bindings[residency.lane.value];
    if (!resident || resident->member.residency != residency)
        throw std::logic_error("stale Qwen4 residency");
    return *resident;
}

void RankProgramImpl::validate_work(const Work& work, runtime::FrameKind kind) const {
    WorkContract{shape,
                 parameters.profile->config.text.vocabulary,
                 parameters.profile->public_tokens,
                 bool(parameters.mtp),
                 bool(parameters.vision),
                 parameters.profile->control_token_limit,
                 resources.plan.batches,
                 resources.plan.decode_routes}
        .validate(work, kind);
    const auto check_resident = [&](const runtime::ExecutionMember& member) {
        const auto& resident = bindings[member.residency.lane.value];
        if (!resident || !same_member(resident->member, member))
            throw std::logic_error("Qwen4 work refers to a stale resident");
    };
    for (const auto& row : work_rows(work)) {
        if (row.ple_raw_tail.has_value() != parameters.profile->config.text.ple.has_value())
            throw std::invalid_argument("Qwen4 PLE token history differs from model configuration");
        check_resident(row.member);
        check_selectors(row.states.at(parameters.profile->local.rank), resources.states->storage());
        check_table(row.main_table, 0, *resources.main);
        if (parameters.mtp) check_table(row.mtp_table, 1, *resources.mtp);
    }
    if (const auto* forward = std::get_if<ForwardWork>(&work.operation);
        forward && forward->prefetch)
        check_resident(forward->prefetch->member);
    if (const auto* context = std::get_if<ContextWork>(&work.operation)) {
        std::vector<std::uint32_t> released;
        released.reserve(context->releases.size());
        for (const auto residency : context->releases) {
            const auto lane = residency.lane.value;
            if (!bindings[lane] || bindings[lane]->member.residency != residency)
                throw std::logic_error("Qwen4 release refers to a stale resident");
            released.push_back(lane);
            if (compute)
                for (const auto& row : work_rows(compute->request.work))
                    if (row.member.residency == residency)
                        throw std::logic_error("Qwen4 resident still has live compute");
        }
        std::sort(released.begin(), released.end());
        const auto is_released = [&](std::uint32_t lane) {
            return std::binary_search(released.begin(), released.end(), lane);
        };
        for (const auto& resident : context->bindings) {
            const auto lane = resident.member.residency.lane.value;
            if ((bindings[lane] && !is_released(lane)) ||
                (bindings[lane] && bindings[lane]->member.residency == resident.member.residency))
                throw std::logic_error("Qwen4 residency is already installed");
            for (std::size_t i = 0; i < bindings.size(); ++i)
                if (bindings[i] && !is_released(i) &&
                    bindings[i]->member.sequence == resident.member.sequence)
                    throw std::logic_error("Qwen4 sequence is already resident");
        }
    }
    const auto& actions =
        kind == runtime::FrameKind::Context ? resources.context_actions : resources.compute_actions;
    actions->validate(local_actions(work.actions, parameters.profile->local.rank));
}

void RankProgramImpl::validate_decision(runtime::ExecutionTicket ticket,
                                        const runtime::DecisionInput& input) const {
    if (!compute || compute->request.ticket != ticket || !compute->decision_requested ||
        compute->decision || input.stage != 0 || compute->phase == ComputePhase::PendingCommit ||
        compute->phase == ComputePhase::Retiring)
        throw std::logic_error("Qwen4 decision does not match the active execution");
    const auto& frame = *compute;
    std::vector<std::uint32_t> positions(frame.rows.size());
    for (std::size_t b = 0; b < frame.rows.size(); ++b)
        if (frame.rows[b].constrained)
            positions[b] = frame.verify ? frame.verify->extents[b] + 1 : 1;
    validate_decision_rows(input, 0, parameters.profile->public_tokens,
                           {positions.data(), frame.rows.size()});
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& input) {
    if (!compute || compute->request.ticket != ticket)
        throw std::logic_error("Qwen4 decision refers to an inactive execution");
    compute->decision   = std::move(input);
    compute->retirement = command;
}

void RankProgramImpl::prepare_commit(runtime::ExecutionTicket ticket, const Commit& commit) const {
    if (!compute || compute->request.ticket != ticket ||
        compute->phase != ComputePhase::PendingCommit)
        throw std::logic_error("Qwen4 commit does not match the pending execution");
    const auto& frame = *compute;
    WorkContract{shape,
                 parameters.profile->config.text.vocabulary,
                 parameters.profile->public_tokens,
                 bool(parameters.mtp),
                 bool(parameters.vision),
                 parameters.profile->control_token_limit,
                 resources.plan.batches,
                 resources.plan.decode_routes}
        .validate_commit(frame.request.work, frame.result.rows, commit);
    for (const auto& row : commit.rows)
        check_selectors(row.states.at(parameters.profile->local.rank), resources.states->storage());
    resources.compute_actions->validate(
        local_actions(commit.actions, parameters.profile->local.rank));
}

bool RankProgramImpl::can_discard(runtime::ExecutionTicket ticket) const {
    if (!compute || compute->request.ticket != ticket) return false;
    return compute->phase == ComputePhase::PendingCommit ||
           compute->phase == ComputePhase::AwaitResult ||
           (compute->phase == ComputePhase::Decision && !compute->decision);
}

} // namespace ninfer::models::qwen4::detail

namespace ninfer::models::qwen4 {
RankProgram::RankProgram(const execution::Parameters& parameters, ExecutionPlan plan,
                         DeviceContext& device, const StartupObserver& observer,
                         ParallelBinding binding)
    : impl_(std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device, observer,
                                                      binding)) {}

GraphPreparationSample RankProgram::prepare_execution(GraphPreparationMode mode) {
    return impl_->initialize_graphs(mode);
}

void RankProgram::release_execution() { impl_->release_graphs(); }

RankProgram::~RankProgram() = default;

SessionPlan RankProgram::session_plan() const {
    auto plan = plan_session(impl_->resources.plan);
    return plan;
}

void RankProgram::validate_work(const Work& work, runtime::FrameKind kind) const {
    impl_->validate_work(work, kind);
}

void RankProgram::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    impl_->start(std::move(request));
}

void RankProgram::validate_decision(runtime::ExecutionTicket ticket,
                                    const runtime::DecisionInput& input) const {
    impl_->validate_decision(ticket, input);
}

void RankProgram::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                         runtime::DecisionInput&& input) {
    impl_->supply(ticket, command, std::move(input));
}

void RankProgram::prepare_commit(runtime::ExecutionTicket ticket, Commit& commit) const {
    impl_->prepare_commit(ticket, commit);
}

void RankProgram::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                         Commit&& commit) {
    impl_->commit(ticket, command, std::move(commit));
}

bool RankProgram::can_discard(runtime::ExecutionTicket ticket) const {
    return impl_->can_discard(ticket);
}

void RankProgram::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    impl_->discard(ticket, command);
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgram::poll() { return impl_->poll(); }

void RankProgram::drain() { impl_->drain(); }

std::optional<GraphMemorySummary> RankProgram::graph_memory_observation() const {
    return impl_->graph_memory;
}

RankMemoryBudget RankProgram::resource_budget() const {
    RankMemoryBudget result;
    const auto& plan                         = impl_->resources.plan;
    result.runtime_reservation_bytes         = plan.device_reservation_bytes();
    result.minimum_runtime_reservation_bytes = plan.capacity.minimum_runtime_reservation_bytes;
    result.context_capacity_bytes            = plan.capacity.device_bytes;
    result.minimum_context_capacity_bytes    = plan.capacity.minimum_device_bytes;
    result.context_control_budget_bytes      = plan.capacity.metadata_budget_bytes;
    result.graphs                            = impl_->graph_memory;
    return result;
}

RankMemoryUsage RankProgram::observe_resources() const { return impl_->observe_resources(); }

MemorySpan RankProgram::input_storage() {
    return impl_->resources.vision ? impl_->resources.vision->staging() : MemorySpan{};
}

void RankProgram::reset_measurement_peaks() noexcept { impl_->reset_measurement_peaks(); }

} // namespace ninfer::models::qwen4
