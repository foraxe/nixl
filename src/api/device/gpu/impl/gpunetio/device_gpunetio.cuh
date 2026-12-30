/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_CUH
#define NIXL_SRC_API_DEVICE_GPU_IMPL_GPUNETIO_DEVICE_GPUNETIO_CUH

#include <gpu/device_types.cuh>
#include <gpu/impl/level_utils.cuh>
#include <gpu/impl/gpunetio/device_gpunetio_compat.cuh>
#include <cstdint>
#include <cuda/atomic>

namespace nixl::gpu::impl::gpunetio {

static_assert(sizeof(GpunetioStatusPayload) <= xfer_status_payload_size);

template<typename T> using device_atomic_ref = cuda::atomic_ref<T, cuda::thread_scope_device>;

template<typename T>
__device__ inline device_atomic_ref<T>
deviceAtomic(T &value) {
    return device_atomic_ref<T>(value);
}

__device__ inline GpunetioStatusPayload *
statusPayload(xferStatusH *status) {
    return reinterpret_cast<GpunetioStatusPayload *>(status->storage);
}

__device__ inline bool
rangeIsValid(uint64_t base, uint64_t length, size_t offset, size_t bytes, uint64_t *address) {
    if (offset > length || bytes > length - offset) {
        return false;
    }
    const uint64_t offset64 = static_cast<uint64_t>(offset);
    const uint64_t bytes64 = static_cast<uint64_t>(bytes);
    if (static_cast<size_t>(offset64) != offset || static_cast<size_t>(bytes64) != bytes) {
        return false;
    }
    if (base > ~uint64_t{0} - offset64) {
        return false;
    }
    *address = base + offset64;
    return *address <= ~uint64_t{0} - bytes64;
}

__device__ inline bool
validView(const GpunetioDeviceView &view, uint32_t role) {
    return view.abi_version == gpunetio_device_view_abi_version && view.role == role &&
        view.context_cookie && view.channels && view.elems;
}

// Copies the fields of a view that standard operations use. They all lie in the first
// gpunetio_device_view_min_size bytes, which a backend of any ABI since 3 allocates, so
// validView() rejects another ABI's view without a read past its end.
__device__ inline GpunetioDeviceView
standardView(const GpunetioDeviceView &view) {
    GpunetioDeviceView copy{};
    copy.abi_version = view.abi_version;
    copy.role = view.role;
    copy.count = view.count;
    copy.context_cookie = view.context_cookie;
    copy.execution_gpu = view.execution_gpu;
    copy.channel_count = view.channel_count;
    copy.elems = view.elems;
    copy.channels = view.channels;
    return copy;
}

#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE

// Every SQ/CQ access below happens while the caller owns the lane (phase SCALAR),
// and a readSession only touches the QP while it owns the lane (phase POSTING).
// The lane's device-scope acquire/release orders the SDK's plain index updates
// between owners, so the SDK needs no atomics or QP lock of its own here. Taking
// the lane needs only acquire ordering: unlockLane's release store publishes.
inline constexpr auto owned_qp_mode = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE;

// PUT publishes its source stores at GPU scope. Everything the NIC reads for a PUT is in
// the memory of the backend's GPU: local views must be VRAM of that GPU, and the SQ and
// its doorbell record are allocated there too, so a store only has to reach GPU scope
// before the doorbell. The submissions below already release at that scope
// (DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU) before the doorbell or the BlueFlame copy.
// A PUT source in host memory would need system scope.
inline constexpr auto putReleaseScope = cuda::thread_scope_device;

__device__ inline void
failLane(GpunetioDeviceLane *lane) {
    deviceAtomic(lane->failed).store(1, cuda::memory_order_relaxed);
    deviceAtomic(lane->phase).store(gpunetio_lane_phase_failed, cuda::memory_order_release);
}

__device__ inline void
unlockLane(GpunetioDeviceLane *lane, bool tail_published = true) {
    const uint32_t phase = lane->failed ?
        gpunetio_lane_phase_failed :
        (lane->next_retire == lane->active_ticket ?
             gpunetio_lane_phase_idle :
             (tail_published ? gpunetio_lane_phase_posted :
                               gpunetio_lane_phase_posted_unpublished));
    deviceAtomic(lane->phase).store(phase, cuda::memory_order_release);
}

// The lane's doorbell mode is a template argument: callers read lane->blue_flame once,
// before taking the lane, and the regular-doorbell path compiles without BlueFlame code.
template<bool blue_flame>
__device__ inline void
publish(GpunetioDeviceLane *lane, doca_gpu_dev_verbs_qp *qp) {
    // BlueFlame PUTs are always published inline, never deferred.
    if (!blue_flame && lane->active_ticket != lane->next_retire) {
        doca_gpu_dev_verbs_submit<owned_qp_mode,
                                  DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU,
                                  DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(qp,
                                                                             lane->active_ticket);
    }
}

// The scalar owner checks every CQE. Polling only the target would skip earlier errors.
struct BlueFlameFields {
    uint64_t *sq_db;
    __be32 *sq_dbrec;
    uint32_t qpn_ds_3ds;
    uint32_t qpn_ds_be;
};

template<bool blue_flame>
__device__ inline nixl_status_t
progress(GpunetioDeviceLane *lane, doca_gpu_dev_verbs_qp *qp, uint64_t target) {
    uint64_t next = lane->next_retire;
    nixl_status_t result = NIXL_SUCCESS;
    while (next < target) {
        // On success the SDK has issued its NIC acquire fence and advanced cqe_ci.
        int rc = compat::pollOne<owned_qp_mode>(qp, next);
        if (blue_flame && rc == EBUSY) {
            // Amortize lane acquisition for BlueFlame latency. Keep status
            // queries bounded so other producers can acquire the lane.
            constexpr int maxPolls = 64;
#pragma unroll 1
            for (int i = 1; i < maxPolls && rc == EBUSY; ++i) {
                rc = compat::pollOne<owned_qp_mode>(qp, next);
            }
        }
        if (rc == EBUSY) {
            result = NIXL_IN_PROG;
            break;
        }
        if (rc != 0) {
            result = NIXL_ERR_BACKEND;
            break;
        }
        ++next;
    }
    if (next != lane->next_retire) {
        // Each successful pollOne already acquired the NIC writes before returning,
        // so the release store publishes the checked prefix without another SYS fence.
        deviceAtomic(lane->next_retire).store(next, cuda::memory_order_release);
    }
    if (result == NIXL_ERR_BACKEND) {
        failLane(lane); // After the successful prefix is visible.
    }
    return result;
}

enum class operation { get, put };

template<operation op, bool append_dump, bool blue_flame>
__device__ inline nixl_status_t
submitLockedImpl(GpunetioDeviceLane *lane,
                 doca_gpu_dev_verbs_qp *qp,
                 uint32_t capacity,
                 uint64_t local_address,
                 uint32_t local_key,
                 uint64_t remote_address,
                 uint32_t remote_key,
                 size_t bytes,
                 uint64_t flags,
                 xferStatusH *status,
                 const BlueFlameFields &bf_fields,
                 bool &released) {
    static_assert(op == operation::get || op == operation::put,
                  "Unsupported native data operation");
    static_assert(!append_dump || op == operation::get, "DUMP is only valid for GET");
    if constexpr (blue_flame) {
        if (!compat::hasBlueFlame || op == operation::get || (flags & nixl::gpu::flags::defer) ||
            bytes > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE) {
            // A BlueFlame QP carries one 64 B WQEBB per notification. Reject shapes that
            // would need the regular doorbell before reserving a slot or mutating status.
            return NIXL_ERR_NOT_SUPPORTED;
        }
    }
    if constexpr (blue_flame && op == operation::put) {
        // Fast path for one-WQE BlueFlame PUT from the CTA's linear thread zero.
        // All QP and lane fields are loaded once into registers before any store so
        // the submission does not serialize on aliased reloads through qp/lane.
        if (!(flags & nixl::gpu::flags::defer) && bytes <= DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE &&
            threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            const uint64_t active = lane->active_ticket;
            const uint64_t next_ret = lane->next_retire;
            const uint64_t generation = lane->generation;
            const uint64_t sq_rsvd = qp->sq_rsvd_index;
            if (active != ~uint64_t{0} && generation != ~uint64_t{0} && sq_rsvd == active &&
                capacity > 0 && active - next_ret < capacity - 1) {
                const uint64_t sq_wqe_pi = qp->sq_wqe_pi;
                const uint32_t qpn_ds_3ds = bf_fields.qpn_ds_3ds;
                const uint32_t qpn_ds_be = bf_fields.qpn_ds_be;
                uint64_t *const sq_db = bf_fields.sq_db;
                __be32 *const sq_dbrec = bf_fields.sq_dbrec;
                const uint64_t ticket = active;
                const uint64_t prod = ticket + 1;
                // Build the WQE from the cached QP fields and stage it in shared
                // memory for the BlueFlame copy into the NIC doorbell buffer.
                __shared__ __align__(16) doca_gpu_dev_verbs_wqe staged;
                const uint64_t c0 =
                    uint64_t(doca_gpu_dev_verbs_bswap32(
                        (static_cast<uint32_t>(ticket) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
                        DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE)) |
                    (uint64_t(qpn_ds_3ds) << 32);
                const uint64_t c1 = uint64_t(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE) << 24;
                const uint64_t r0 = doca_gpu_dev_verbs_bswap64(remote_address);
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
                const uint32_t rk = remote_key;
                const uint32_t lk = local_key;
#else
                const uint32_t rk = doca_gpu_dev_verbs_bswap32(remote_key);
                const uint32_t lk = doca_gpu_dev_verbs_bswap32(local_key);
#endif
                const uint64_t r1 = uint64_t(rk);
                const uint64_t d0 =
                    uint64_t(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(bytes))) |
                    (uint64_t(lk) << 32);
                const uint64_t d1 = doca_gpu_dev_verbs_bswap64(local_address);
                auto *const staged64 = reinterpret_cast<uint64_t *>(&staged);
                staged64[0] = c0;
                staged64[1] = c1;
                staged64[2] = r0;
                staged64[3] = r1;
                staged64[4] = d0;
                staged64[5] = d1;
                const bool advance = sq_wqe_pi < prod;
#if defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
                if (advance) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    void *const bf_ptr = (void *)doca_gpu_dev_verbs_load_const((uintptr_t *)&sq_db);
                    uint64_t *const wqe64 = (uint64_t *)&staged;
                    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 64;"
                                 :
                                 : "l"(bf_ptr), "l"(wqe64));
                }
#endif
                if (advance) {
                    const uint32_t dbr_val = static_cast<uint32_t>(
                        doca_gpu_dev_verbs_prepare_dbr(static_cast<uint32_t>(prod)));
                    asm volatile("st.relaxed.sys.global.b32 [%0], %1;"
                                 :
                                 : "l"(sq_dbrec), "r"(dbr_val)
                                 : "memory");
                }
                if (advance) {
                    asm volatile("fence.release.gpu;" ::: "memory");
                    const uint64_t db_val =
                        uint64_t(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(prod)
                                                            << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT)) |
                        (uint64_t(qpn_ds_be) << 32);
                    doca_gpu_dev_verbs_store_relaxed_mmio(sq_db, db_val);
                }
                const uint64_t new_pi = sq_wqe_pi < prod ? prod : sq_wqe_pi;
                qp->sq_lock = 0;
                qp->sq_wqe_pi = new_pi;
                qp->sq_rsvd_index = prod;
                qp->sq_ready_index = prod;
                lane->generation = generation + 1;
                lane->active_ticket = prod;
                if (status) {
                    auto *payload = statusPayload(status);
                    *payload = {lane, ticket, NIXL_IN_PROG, 1};
                    status->mode = exec_mode_t::GPUNETIO_DIRECT;
                }
                deviceAtomic(lane->phase)
                    .store(next_ret == prod ? gpunetio_lane_phase_idle : gpunetio_lane_phase_posted,
                           cuda::memory_order_release);
                released = true;
                return NIXL_IN_PROG;
            }
        }
    }
    const uint64_t chunks = 1 + (bytes - 1) / DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
    constexpr uint64_t consistency_wqes = append_dump ? 1 : 0;
    if (chunks + consistency_wqes > ~uint64_t{0} - lane->active_ticket) {
        return NIXL_ERR_BACKEND;
    }
    if (lane->generation == ~uint64_t{0}) {
        return NIXL_ERR_BACKEND;
    }
    ++lane->generation;
    uint64_t ticket = 0;
    size_t offset = 0;
    do {
        // Retire before reserve: the SDK availability wait does not propagate CQ errors.
        if (lane->active_ticket - lane->next_retire >= capacity - 1) {
            // A full queue may hold deferred WQEs; nothing is added while waiting.
            publish<blue_flame>(lane, qp);
            do {
                // Retire every completed CQE, not just one, before checking capacity again.
                if (progress<blue_flame>(lane, qp, lane->active_ticket) == NIXL_ERR_BACKEND) {
                    return NIXL_ERR_BACKEND;
                }
            } while (lane->active_ticket - lane->next_retire >= capacity - 1);
        }
        const size_t remaining = bytes - offset;
        const size_t chunk = remaining < DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE ?
            remaining :
            DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
        // The capacity check above retired this slot's previous WQE, which is what the SDK's
        // availability check would poll the CQ for.
        ticket = doca_gpu_dev_verbs_reserve_wq_slots<owned_qp_mode>(
            qp, 1, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        auto *wqe = doca_gpu_dev_verbs_get_wqe_ptr(qp, ticket);
        // Signal each transfer; completion is checked in FIFO order.
        constexpr auto ctrl = DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE;
        if constexpr (op == operation::get) {
            doca_gpu_dev_verbs_wqe_prepare_read(qp,
                                                wqe,
                                                ticket,
                                                ctrl,
                                                remote_address + offset,
                                                remote_key,
                                                local_address + offset,
                                                local_key,
                                                chunk);
        } else if constexpr (op == operation::put) {
            auto prepare = [&](doca_gpu_dev_verbs_wqe *dst) {
                doca_gpu_dev_verbs_wqe_prepare_write(qp,
                                                     dst,
                                                     ticket,
                                                     DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE,
                                                     ctrl,
                                                     0,
                                                     remote_address + offset,
                                                     remote_key,
                                                     local_address + offset,
                                                     local_key,
                                                     chunk);
            };
            prepare(wqe);
            if constexpr (blue_flame) {
                // The QP lock is per lane, but shared storage is per CTA. Only
                // linear thread zero may stage a WQE, even across engines.
                const bool stage = threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
                // cp.async.bulk reads the staged WQE and needs only a 16 B aligned source.
                __shared__ __align__(16) doca_gpu_dev_verbs_wqe staged;
                if (stage) {
                    prepare(&staged);
                }
                doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
                lane->active_ticket = ticket + 1;
                // Both submissions release this thread's payload and SQ stores at GPU scope
                // before the BlueFlame copy or the doorbell (see putReleaseScope).
                if (stage) {
                    doca_gpu_dev_verbs_submit_bf<owned_qp_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                        qp, ticket + 1, &staged);
                } else {
                    doca_gpu_dev_verbs_submit_db<owned_qp_mode, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                        qp, ticket + 1);
                }
                break;
            }
        }
        doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
        lane->active_ticket = ticket + 1;
        offset += chunk;
    } while (offset < bytes);
    if constexpr (append_dump) {
        // DUMP reads and discards one local byte; the GET destination stays registered
        // until this final CQE completes. Check READ and DUMP errors in the same FIFO.
        if (lane->active_ticket - lane->next_retire >= capacity - 1) {
            publish<blue_flame>(lane, qp);
            do {
                if (progress<blue_flame>(lane, qp, lane->active_ticket) == NIXL_ERR_BACKEND) {
                    return NIXL_ERR_BACKEND;
                }
            } while (lane->active_ticket - lane->next_retire >= capacity - 1);
        }
        ticket = doca_gpu_dev_verbs_reserve_wq_slots<owned_qp_mode>(
            qp, 1, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK);
        doca_gpu_dev_verbs_wqe_prepare_dump(qp,
                                            doca_gpu_dev_verbs_get_wqe_ptr(qp, ticket),
                                            ticket,
                                            DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                            local_address,
                                            local_key,
                                            1);
        doca_gpu_dev_verbs_mark_wqes_ready<owned_qp_mode>(qp, ticket, ticket);
        lane->active_ticket = ticket + 1;
    }
    if (!(flags & nixl::gpu::flags::defer)) {
        publish<blue_flame>(lane, qp);
    }
    if (status) {
        auto *payload = statusPayload(status);
        *payload = {lane, ticket, NIXL_IN_PROG, 1};
        status->mode = exec_mode_t::GPUNETIO_DIRECT;
    }
    return NIXL_IN_PROG;
}

template<operation op, bool blue_flame>
__device__ inline nixl_status_t
submitLocked(GpunetioDeviceLane *lane,
             doca_gpu_dev_verbs_qp *qp,
             uint64_t local_address,
             uint32_t local_key,
             uint64_t remote_address,
             uint32_t remote_key,
             size_t bytes,
             uint64_t flags,
             xferStatusH *status,
             const BlueFlameFields &bf_fields,
             bool &released) {
    // A bound lane keeps its QP, and a rebind writes a fresh lane, so the QP is checked
    // only until a GET or PUT on a need_mcst=false QP stores its capacity.
    uint32_t capacity = lane->capacity;
    if (lane->failed || !qp || (!capacity && !compat::usesGpuSmDoorbell(qp))) {
        failLane(lane);
        return NIXL_ERR_BACKEND;
    }
    if (!capacity) {
        auto *cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
        capacity = cq ? min(uint32_t(qp->sq_wqe_num), cq->cqe_num) : 0;
        if (capacity < 2) {
            return NIXL_ERR_BACKEND;
        }
        if (compat::needsDump(qp)) {
            // Leave capacity uncached: older ABI-3 consumers must still check MCST.
            constexpr bool append_dump = op == operation::get;
            return submitLockedImpl<op, append_dump, blue_flame>(lane,
                                                                 qp,
                                                                 capacity,
                                                                 local_address,
                                                                 local_key,
                                                                 remote_address,
                                                                 remote_key,
                                                                 bytes,
                                                                 flags,
                                                                 status,
                                                                 bf_fields,
                                                                 released);
        }
        lane->capacity = capacity;
    }
    return submitLockedImpl<op, false, blue_flame>(lane,
                                                   qp,
                                                   capacity,
                                                   local_address,
                                                   local_key,
                                                   remote_address,
                                                   remote_key,
                                                   bytes,
                                                   flags,
                                                   status,
                                                   bf_fields,
                                                   released);
}

template<operation op, level_t level>
__device__ inline nixl_status_t
submit(const memViewElem &local,
       const memViewElem &remote,
       size_t bytes,
       unsigned channel,
       uint64_t flags,
       xferStatusH *status) {
    if (flags & ~nixl::gpu::flags::defer) {
        return NIXL_ERR_INVALID_PARAM;
    }
    // Validation reads the views, then their elements and the lane. None of it is in L1 after
    // the previous call's acquire, so each level's loads are issued together, before any of
    // its checks: two L2 round trips instead of one per dependent field.
    const auto *r = static_cast<const GpunetioDeviceView *>(remote.mvh);
    const auto *l = static_cast<const GpunetioDeviceView *>(local.mvh);
    GpunetioDeviceView rv{}, lv{};
    if (r) {
        rv = standardView(*r);
    }
    if (l) {
        lv = standardView(*l);
    }
    if (status) {
        if (status->mode != exec_mode_t{} && status->mode != exec_mode_t::GPUNETIO_DIRECT) {
            return NIXL_ERR_INVALID_PARAM;
        }
        // A request retired by another poller, or on a failed channel, is final even if its
        // handle was never polled; only a still-outstanding request blocks reuse. Like
        // pollStatus, this reads old->lane: the engine that accepted it must still exist.
        const auto *old = statusPayload(status);
        if (status->mode == exec_mode_t::GPUNETIO_DIRECT && old->initialized &&
            old->cached_status == NIXL_IN_PROG && old->lane &&
            old->ticket >= deviceAtomic(old->lane->next_retire).load(cuda::memory_order_acquire) &&
            deviceAtomic(old->lane->phase).load(cuda::memory_order_acquire) !=
                gpunetio_lane_phase_failed) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
    }
    if (!r || !l || !bytes || !validView(rv, gpunetio_device_view_role_remote) ||
        !validView(lv, gpunetio_device_view_role_local) || remote.index >= rv.count ||
        local.index >= lv.count || lv.context_cookie != rv.context_cookie ||
        lv.execution_gpu != rv.execution_gpu || lv.channels != rv.channels ||
        channel >= rv.channel_count) {
        return NIXL_ERR_INVALID_PARAM;
    }
    auto *lane = rv.channels + channel;
    // The host sets the QP and the doorbell mode when it binds the lane: read both once,
    // before taking the lane, so the locked path does not wait for them.
    auto *const qp = lane->qp;
    const bool blue_flame = lane->blue_flame;
    // Immutable QP fields are loaded before lane acquisition so these cache lines are
    // in registers by the time the BlueFlame fast path prepares and rings the WQE.
    BlueFlameFields bf_fields{};
    if constexpr (op == operation::put) {
        if (blue_flame) {
            bf_fields.qpn_ds_3ds = qp->sq_num_shift8_be_3ds;
            bf_fields.qpn_ds_be = qp->sq_num_shift8_be;
            bf_fields.sq_db = qp->sq_db;
            bf_fields.sq_dbrec = qp->sq_dbrec;
        }
    }
    const GpunetioViewElem re = rv.elems[remote.index];
    const GpunetioViewElem le = lv.elems[local.index];
    // A THREAD producer needs no fence of its own: the SDK's GPU-scope release before the
    // doorbell covers its source stores, and a deferred PUT reaches a later publisher through
    // the lane's release/acquire (see putReleaseScope).
    auto phase = deviceAtomic(lane->phase);
    // The idle lane is the common steady state: acquire it with one atomic instead of
    // an acquire load followed by a CAS. On failure the failed CAS supplies the phase.
    uint32_t previous = gpunetio_lane_phase_idle;
    bool acquired = phase.compare_exchange_strong(previous,
                                                  gpunetio_lane_phase_scalar,
                                                  cuda::memory_order_acquire,
                                                  cuda::memory_order_acquire);
    // Retry without sleeping: a nanosleep backoff measured slower
    // with 128 THREAD callers sharing one channel.
    while (!acquired) {
        if (previous == gpunetio_lane_phase_failed) {
            return NIXL_ERR_BACKEND;
        }
        if (previous == gpunetio_lane_phase_posting) {
            return NIXL_ERR_NOT_ALLOWED; // A readSession owns the lane until finish().
        }
        if (previous == gpunetio_lane_phase_idle || previous == gpunetio_lane_phase_posted ||
            previous == gpunetio_lane_phase_posted_unpublished) {
            if (phase.compare_exchange_weak(previous,
                                            gpunetio_lane_phase_scalar,
                                            cuda::memory_order_acquire,
                                            cuda::memory_order_acquire)) {
                acquired = true;
                break;
            }
            continue;
        }
        previous = phase.load(cuda::memory_order_acquire);
    }
    uint64_t ra, la;
    if (!re.valid || re.peer_slot != gpunetio_remote_peer_slot ||
        !rangeIsValid(re.base, re.length, remote.offset, bytes, &ra) || !le.valid ||
        le.peer_slot != gpunetio_local_peer_slot ||
        !rangeIsValid(le.base, le.length, local.offset, bytes, &la)) {
        phase.store(previous, cuda::memory_order_release);
        return NIXL_ERR_INVALID_PARAM;
    }
    // Unlock inside this branch before leaving this function: same-warp callers may contend.
    bool released = false;
    const auto result = blue_flame ?
        submitLocked<op, true>(
            lane, qp, la, le.key, ra, re.key, bytes, flags, status, bf_fields, released) :
        submitLocked<op, false>(
            lane, qp, la, le.key, ra, re.key, bytes, flags, status, bf_fields, released);
    if (!released) {
        const bool published = blue_flame || !(flags & nixl::gpu::flags::defer);
        unlockLane(lane,
                   result == NIXL_IN_PROG ? published : previous == gpunetio_lane_phase_posted);
    }
    return result;
}

__device__ inline nixl_status_t
pollStatus(xferStatusH &status) {
    auto *payload = statusPayload(&status);
    if (!payload->initialized || !payload->lane) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (payload->cached_status != NIXL_IN_PROG) {
        return static_cast<nixl_status_t>(payload->cached_status);
    }
    auto *lane = payload->lane;
    // Bound-lane constants, read before the acquires below (see submit).
    auto *const qp = lane->qp;
    const bool blue_flame = lane->blue_flame;
    auto phase = deviceAtomic(lane->phase);
    // After a put the lane is posted; acquire it with one CAS overlapped with the
    // retirement load instead of a load followed by a CAS.
    uint32_t previous = gpunetio_lane_phase_posted;
    bool poll_acquired = phase.compare_exchange_strong(previous,
                                                       gpunetio_lane_phase_scalar,
                                                       cuda::memory_order_acquire,
                                                       cuda::memory_order_acquire);
    const uint64_t retired = deviceAtomic(lane->next_retire).load(cuda::memory_order_acquire);
    if (payload->ticket < retired) {
        if (poll_acquired) {
            phase.store(gpunetio_lane_phase_posted, cuda::memory_order_release);
        }
        payload->cached_status = NIXL_SUCCESS;
        return NIXL_SUCCESS;
    }
    // Only a POSTED lane has requests to retire.
    bool need_publish = false;
    while (!poll_acquired) {
        if (previous == gpunetio_lane_phase_failed) {
            // Acquiring FAILED also acquires the successfully checked prefix before the error.
            const auto result =
                payload->ticket < deviceAtomic(lane->next_retire).load(cuda::memory_order_acquire) ?
                NIXL_SUCCESS :
                NIXL_ERR_BACKEND;
            payload->cached_status = result;
            return result;
        }
        if (previous != gpunetio_lane_phase_posted &&
            previous != gpunetio_lane_phase_posted_unpublished) {
            return NIXL_IN_PROG;
        }
        need_publish = previous == gpunetio_lane_phase_posted_unpublished;
        if (phase.compare_exchange_weak(previous,
                                        gpunetio_lane_phase_scalar,
                                        cuda::memory_order_acquire,
                                        cuda::memory_order_acquire)) {
            poll_acquired = true;
            break;
        }
    }
    // Retire every completed CQE, not only this request's, so other pollers resolve
    // on the lock-free fast path. A failure after this request keeps its success.
    if (blue_flame) {
        publish<true>(lane, qp);
    } else if (need_publish) {
        publish<false>(lane, qp);
    }
    // Stay on the lane for a bounded spin so short waits do not pay a lane
    // acquire/release per CQ poll, while other producers still get a turn.
    constexpr int maxSpins = 64;
#pragma unroll 1
    for (int spin = 0; spin < maxSpins; ++spin) {
        if (blue_flame) {
            progress<true>(lane, qp, lane->active_ticket);
        } else {
            progress<false>(lane, qp, lane->active_ticket);
        }
        if (payload->ticket < lane->next_retire || lane->failed) {
            break;
        }
    }
    nixl_status_t result = NIXL_IN_PROG;
    if (payload->ticket < lane->next_retire) {
        result = NIXL_SUCCESS;
    } else if (lane->failed) {
        result = NIXL_ERR_BACKEND;
    }
    payload->cached_status = result;
    unlockLane(lane, true);
    return result;
}

// Reusable binding for repeated single-chunk PUTs from the same views and channel.
// preparePut performs the view/element checks once; putPrepared then only acquires the
// lane and submits using the cached addresses, keys, and immutable QP fields.
struct PreparedPut {
    GpunetioDeviceLane *lane = nullptr;
    doca_gpu_dev_verbs_qp *qp = nullptr;
    BlueFlameFields bf_fields{};
    uint64_t local_address = 0;
    uint64_t remote_address = 0;
    uint64_t max_bytes = 0;
    uint32_t local_key = 0;
    uint32_t remote_key = 0;
    uint64_t bf_c1 = 0;
    uint64_t bf_r0 = 0;
    uint64_t bf_r1 = 0;
    uint64_t bf_lkey_hi = 0;
    uint64_t bf_d1 = 0;
    uint8_t blue_flame = 0;
    uint8_t initialized = 0;
};

__device__ inline nixl_status_t
preparePut(const memViewElem &local, const memViewElem &remote, unsigned channel,
           PreparedPut &out) {
    out = PreparedPut{};
    const auto *r = static_cast<const GpunetioDeviceView *>(remote.mvh);
    const auto *l = static_cast<const GpunetioDeviceView *>(local.mvh);
    if (!r || !l) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const GpunetioDeviceView rv = standardView(*r);
    const GpunetioDeviceView lv = standardView(*l);
    if (!validView(rv, gpunetio_device_view_role_remote) ||
        !validView(lv, gpunetio_device_view_role_local) || remote.index >= rv.count ||
        local.index >= lv.count || lv.context_cookie != rv.context_cookie ||
        lv.execution_gpu != rv.execution_gpu || lv.channels != rv.channels ||
        channel >= rv.channel_count) {
        return NIXL_ERR_INVALID_PARAM;
    }
    auto *const lane = rv.channels + channel;
    auto *const qp = lane->qp;
    const GpunetioViewElem re = rv.elems[remote.index];
    const GpunetioViewElem le = lv.elems[local.index];
    uint64_t ra = 0, la = 0;
    if (!re.valid || re.peer_slot != gpunetio_remote_peer_slot ||
        !rangeIsValid(re.base, re.length, remote.offset, 0, &ra) || !le.valid ||
        le.peer_slot != gpunetio_local_peer_slot ||
        !rangeIsValid(le.base, le.length, local.offset, 0, &la)) {
        return NIXL_ERR_INVALID_PARAM;
    }
    uint64_t max_bytes = min(re.length - remote.offset, le.length - local.offset);
    const uint64_t room = ~uint64_t{0} - max(la, ra);
    if (max_bytes > room) {
        max_bytes = room;
    }
    if (!max_bytes) {
        return NIXL_ERR_INVALID_PARAM;
    }
    out.lane = lane;
    out.qp = qp;
    out.local_address = la;
    out.remote_address = ra;
    out.local_key = le.key;
    out.remote_key = re.key;
    out.max_bytes = max_bytes;
    out.blue_flame = lane->blue_flame ? 1 : 0;
    if (out.blue_flame && qp) {
        out.bf_fields.qpn_ds_3ds = qp->sq_num_shift8_be_3ds;
        out.bf_fields.qpn_ds_be = qp->sq_num_shift8_be;
        out.bf_fields.sq_db = qp->sq_db;
        out.bf_fields.sq_dbrec = qp->sq_dbrec;
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
        const uint32_t lk = le.key;
        const uint32_t rk = re.key;
#else
        const uint32_t lk = doca_gpu_dev_verbs_bswap32(le.key);
        const uint32_t rk = doca_gpu_dev_verbs_bswap32(re.key);
#endif
        out.bf_c1 = uint64_t(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE) << 24;
        out.bf_r0 = doca_gpu_dev_verbs_bswap64(ra);
        out.bf_r1 = uint64_t(rk);
        out.bf_lkey_hi = uint64_t(lk) << 32;
        out.bf_d1 = doca_gpu_dev_verbs_bswap64(la);
    }
    out.initialized = 1;
    return NIXL_SUCCESS;
}

__device__ inline nixl_status_t
submitPreparedBlueFlame(GpunetioDeviceLane *lane,
                        doca_gpu_dev_verbs_qp *qp,
                        const PreparedPut &prepared,
                        size_t bytes,
                        xferStatusH *status,
                        bool &released) {
    const uint64_t active = lane->active_ticket;
    const uint64_t next_ret = lane->next_retire;
    const uint64_t generation = lane->generation;
    const uint64_t sq_rsvd = qp->sq_rsvd_index;
    const uint32_t capacity = lane->capacity;
    if (lane->failed || active == ~uint64_t{0} || generation == ~uint64_t{0} ||
        sq_rsvd != active || capacity <= 1 || active - next_ret >= capacity - 1) {
        return submitLocked<operation::put, true>(lane,
                                                  qp,
                                                  prepared.local_address,
                                                  prepared.local_key,
                                                  prepared.remote_address,
                                                  prepared.remote_key,
                                                  bytes,
                                                  uint64_t{0},
                                                  status,
                                                  prepared.bf_fields,
                                                  released);
    }
    const uint64_t sq_wqe_pi = qp->sq_wqe_pi;
    uint64_t *const sq_db = prepared.bf_fields.sq_db;
    __be32 *const sq_dbrec = prepared.bf_fields.sq_dbrec;
    const uint64_t ticket = active;
    const uint64_t prod = ticket + 1;
    __shared__ __align__(16) doca_gpu_dev_verbs_wqe staged;
    const uint64_t c0 =
        uint64_t(doca_gpu_dev_verbs_bswap32(
            (static_cast<uint32_t>(ticket) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
            DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE)) |
        (uint64_t(prepared.bf_fields.qpn_ds_3ds) << 32);
    const uint64_t d0 = uint64_t(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(bytes))) |
        prepared.bf_lkey_hi;
    auto *const staged64 = reinterpret_cast<uint64_t *>(&staged);
    staged64[0] = c0;
    staged64[1] = prepared.bf_c1;
    staged64[2] = prepared.bf_r0;
    staged64[3] = prepared.bf_r1;
    staged64[4] = d0;
    staged64[5] = prepared.bf_d1;
    const bool advance = sq_wqe_pi < prod;
#if defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    if (advance) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        void *const bf_ptr = (void *)doca_gpu_dev_verbs_load_const((uintptr_t *)&sq_db);
        uint64_t *const wqe64 = (uint64_t *)&staged;
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 64;"
                     :
                     : "l"(bf_ptr), "l"(wqe64));
    }
#endif
    if (advance) {
        const uint32_t dbr_val = static_cast<uint32_t>(
            doca_gpu_dev_verbs_prepare_dbr(static_cast<uint32_t>(prod)));
        asm volatile("st.relaxed.sys.global.b32 [%0], %1;"
                     :
                     : "l"(sq_dbrec), "r"(dbr_val)
                     : "memory");
    }
    if (advance) {
        asm volatile("fence.release.gpu;" ::: "memory");
        const uint64_t db_val =
            uint64_t(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(prod)
                                                << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT)) |
            (uint64_t(prepared.bf_fields.qpn_ds_be) << 32);
        doca_gpu_dev_verbs_store_relaxed_mmio(sq_db, db_val);
    }
    const uint64_t new_pi = sq_wqe_pi < prod ? prod : sq_wqe_pi;
    qp->sq_lock = 0;
    qp->sq_wqe_pi = new_pi;
    qp->sq_rsvd_index = prod;
    qp->sq_ready_index = prod;
    lane->generation = generation + 1;
    lane->active_ticket = prod;
    if (status) {
        auto *payload = statusPayload(status);
        *payload = {lane, ticket, NIXL_IN_PROG, 1};
        status->mode = exec_mode_t::GPUNETIO_DIRECT;
    }
    deviceAtomic(lane->phase)
        .store(next_ret == prod ? gpunetio_lane_phase_idle : gpunetio_lane_phase_posted,
               cuda::memory_order_release);
    released = true;
    return NIXL_IN_PROG;
}

__device__ inline nixl_status_t
putPrepared(PreparedPut &prepared, size_t bytes, uint64_t flags, xferStatusH *status) {
    if (!prepared.initialized || !prepared.lane || !prepared.qp) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (flags & ~nixl::gpu::flags::defer) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (flags & nixl::gpu::flags::defer) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (!bytes || bytes > prepared.max_bytes) {
        return NIXL_ERR_INVALID_PARAM;
    }
    if (bytes > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (status) {
        if (status->mode != exec_mode_t{} && status->mode != exec_mode_t::GPUNETIO_DIRECT) {
            return NIXL_ERR_INVALID_PARAM;
        }
        const auto *old = statusPayload(status);
        if (status->mode == exec_mode_t::GPUNETIO_DIRECT && old->initialized &&
            old->cached_status == NIXL_IN_PROG && old->lane &&
            old->ticket >=
                deviceAtomic(old->lane->next_retire).load(cuda::memory_order_acquire) &&
            deviceAtomic(old->lane->phase).load(cuda::memory_order_acquire) !=
                gpunetio_lane_phase_failed) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
    }
    auto *const lane = prepared.lane;
    auto *const qp = prepared.qp;
    auto phase = deviceAtomic(lane->phase);
    uint32_t previous = gpunetio_lane_phase_idle;
    bool acquired = phase.compare_exchange_strong(previous,
                                                  gpunetio_lane_phase_scalar,
                                                  cuda::memory_order_acquire,
                                                  cuda::memory_order_acquire);
    while (!acquired) {
        if (previous == gpunetio_lane_phase_failed) {
            return NIXL_ERR_BACKEND;
        }
        if (previous == gpunetio_lane_phase_posting) {
            return NIXL_ERR_NOT_ALLOWED;
        }
        if (previous == gpunetio_lane_phase_idle || previous == gpunetio_lane_phase_posted ||
            previous == gpunetio_lane_phase_posted_unpublished) {
            if (phase.compare_exchange_weak(previous,
                                            gpunetio_lane_phase_scalar,
                                            cuda::memory_order_acquire,
                                            cuda::memory_order_acquire)) {
                acquired = true;
                break;
            }
            continue;
        }
        previous = phase.load(cuda::memory_order_acquire);
    }
    bool released = false;
    const auto result = prepared.blue_flame ?
        submitPreparedBlueFlame(lane, qp, prepared, bytes, status, released) :
        submitLocked<operation::put, false>(lane,
                                            qp,
                                            prepared.local_address,
                                            prepared.local_key,
                                            prepared.remote_address,
                                            prepared.remote_key,
                                            bytes,
                                            flags,
                                            status,
                                            prepared.bf_fields,
                                            released);
    if (!released) {
        const bool published = prepared.blue_flame || !(flags & nixl::gpu::flags::defer);
        unlockLane(lane,
                   result == NIXL_IN_PROG ? published :
                                            previous == gpunetio_lane_phase_posted);
    }
    return result;
}

#endif

template<level_t level>
__device__ nixl_status_t
getXferStatus(xferStatusH &status) {
#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
    if constexpr (level != level_t::GRID) {
        nixl_status_t result = NIXL_IN_PROG;
        if (isLeader<level>()) {
            result = pollStatus(status);
        }
        result = broadcastStatus<level>(result);
        if constexpr (level == level_t::WARP) {
            sync<level>();
        }
        return result;
    }
#endif
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
get(const memViewElem &dst,
    const memViewElem &src,
    size_t bytes,
    unsigned channel,
    uint64_t flags,
    xferStatusH *status) {
#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
    if constexpr (level != level_t::GRID) {
        sync<level>();
        nixl_status_t result = NIXL_IN_PROG;
        if (isLeader<level>()) {
            result = submit<operation::get, level>(dst, src, bytes, channel, flags, status);
        }
        result = broadcastStatus<level>(result);
        if constexpr (level == level_t::WARP) {
            sync<level>();
        }
        return result;
    }
#endif
    return NIXL_ERR_NOT_SUPPORTED;
}

template<level_t level>
__device__ nixl_status_t
put(const memViewElem &src,
    const memViewElem &dst,
    size_t bytes,
    unsigned channel,
    uint64_t flags,
    xferStatusH *status) {
#if NIXL_GPUNETIO_DEVICE_API_HAS_SDK_PROFILE
    if constexpr (level != level_t::GRID) {
        // Each collective producer releases its stores before the leader posts.
        // A THREAD producer is covered by the doorbell path (see putReleaseScope).
        if constexpr (level != level_t::THREAD) {
            cuda::atomic_thread_fence(cuda::memory_order_release, putReleaseScope);
        }
        sync<level>();
        nixl_status_t result = NIXL_IN_PROG;
        if (isLeader<level>()) {
            result = submit<operation::put, level>(src, dst, bytes, channel, flags, status);
        }
        result = broadcastStatus<level>(result);
        if constexpr (level == level_t::WARP) {
            sync<level>();
        }
        return result;
    }
#endif
    return NIXL_ERR_NOT_SUPPORTED;
}

__device__ inline void *
getPtr(void *, size_t) {
    return nullptr;
}

} // namespace nixl::gpu::impl::gpunetio
#endif
