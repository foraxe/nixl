/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef SYNC_H
#define SYNC_H
#include "common/util.h"
#include "nixl_params.h"
#include "absl/synchronization/mutex.h"
#include <shared_mutex>

class nixlLock {
    public:
        explicit nixlLock(const nixl_thread_sync_t sync_mode) : mode_(sync_mode) {}

        void lock() {
            if (mode_ != nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE) {
                m.lock();
            }
        }

        void lock_shared() {
            if (mode_ == nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT) {
                m.lock();
            } else if (mode_ == nixl_thread_sync_t::NIXL_THREAD_SYNC_RW) {
                m.lock_shared();
            }
        }

        void unlock() {
            if (mode_ != nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE) {
                m.unlock();
            }
        }

        void unlock_shared() {
            if (mode_ == nixl_thread_sync_t::NIXL_THREAD_SYNC_STRICT) {
                m.unlock();
            } else if (mode_ == nixl_thread_sync_t::NIXL_THREAD_SYNC_RW) {
                m.unlock_shared();
            }
        }

        void assertHeld(bool writer = true) {
            if (mode_ == nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE) {
                return;
            }
            if (writer) {
                m.AssertHeld();
            } else {
                m.AssertReaderHeld();
            }
        }

    private:
        nixl_thread_sync_t mode_;
        absl::Mutex m;
};

#define NIXL_LOCK_GUARD(lock) const std::lock_guard<nixlLock> UNIQUE_NAME(lock_guard) (lock)
#define NIXL_SHARED_LOCK_GUARD(lock) const std::shared_lock<nixlLock> UNIQUE_NAME(lock_guard) (lock)

#endif /* SYNC_H */
