// Copyright (c) 2024 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SOURCE_OPT_SHADER_OPT_PASS_H_
#define SOURCE_OPT_SHADER_OPT_PASS_H_

#include <memory>
#include <vector>

#include "source/opt/ir_context.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// A composite optimization pass that runs a two-round pipeline:
//   Round 1: strip-debug -> fold -> strip-debug
//   Round 2: strip-debug -> fold -> strip-debug
//
// Each sub-pass operates on a fresh analysis snapshot of the current module
// state.  Between sub-passes the IRContext analysis cache is invalidated so
// that control-flow, constant-usage, and other derived data are rebuilt from
// the module as it exists at that point.
//
// Before each round the module is snapshotted.  If any sub-pass fails during
// a round the snapshot is restored so that validation can still proceed on the
// pre-round module.
class ShaderOptPass : public Pass {
 public:
  ShaderOptPass() = default;

  const char* name() const override { return "shader-opt"; }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes;
  }

 private:
  // Run one round of the pipeline: strip-debug -> fold -> strip-debug.
  // Returns Failure if any sub-pass fails; SuccessWithChange if the module
  // was modified; SuccessWithoutChange otherwise.
  Status RunOneRound();

  // Take a binary snapshot of the module so it can be restored on failure.
  std::vector<uint32_t> SnapshotModule();

  // Restore the module from a previously taken binary snapshot.
  void RestoreModule(const std::vector<uint32_t>& snapshot);

  // Invalidate all analyses in the IRContext so the next sub-pass rebuilds
  // from the current module state.
  void InvalidateAllAnalyses();
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_SHADER_OPT_PASS_H_
