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

#include "source/opt/shader_opt_pass.h"

#include "source/opt/fold_spec_constant_op_and_composite_pass.h"
#include "source/opt/ir_context.h"
#include "source/opt/ir_loader.h"
#include "source/opt/strip_debug_info_pass.h"
#include "spirv-tools/libspirv.hpp"

namespace spvtools {
namespace opt {

std::vector<uint32_t> ShaderOptPass::SnapshotModule() {
  std::vector<uint32_t> binary;
  context()->module()->ToBinary(&binary, false);
  return binary;
}

void ShaderOptPass::RestoreModule(const std::vector<uint32_t>& snapshot) {
  auto new_module = std::unique_ptr<Module>(new Module());
  new_module->SetContext(context());
  IrLoader loader(context()->consumer(), new_module.get());

  spv_context parse_ctx = spvContextCreate(context()->GetTargetEnv());
  spv_result_t status = spvBinaryParse(
      parse_ctx, &loader, snapshot.data(), snapshot.size(),
      [](void* builder, spv_endianness_t, uint32_t magic, uint32_t version,
         uint32_t generator, uint32_t id_bound, uint32_t reserved) {
        reinterpret_cast<IrLoader*>(builder)->SetModuleHeader(
            magic, version, generator, id_bound, reserved);
        return SPV_SUCCESS;
      },
      [](void* builder, const spv_parsed_instruction_t* inst) {
        return reinterpret_cast<IrLoader*>(builder)->AddInstruction(inst)
                   ? SPV_SUCCESS
                   : SPV_ERROR_INVALID_BINARY;
      },
      nullptr);
  loader.EndModule();
  spvContextDestroy(parse_ctx);

  if (status == SPV_SUCCESS) {
    context()->SetModule(std::move(new_module));
  }
}

void ShaderOptPass::InvalidateAllAnalyses() {
  context()->InvalidateAnalysesExceptFor(IRContext::kAnalysisNone);
}

Pass::Status ShaderOptPass::RunOneRound() {
  bool changed = false;

  // Sub-pass 1: Strip debug info.
  {
    StripDebugInfoPass strip_pass;
    strip_pass.SetMessageConsumer(consumer());
    Status status = strip_pass.Run(context());
    if (status == Status::Failure) return Status::Failure;
    if (status == Status::SuccessWithChange) changed = true;
    InvalidateAllAnalyses();
  }

  // Sub-pass 2: Fold spec constants and composites.
  {
    FoldSpecConstantOpAndCompositePass fold_pass;
    fold_pass.SetMessageConsumer(consumer());
    Status status = fold_pass.Run(context());
    if (status == Status::Failure) return Status::Failure;
    if (status == Status::SuccessWithChange) changed = true;
    InvalidateAllAnalyses();
  }

  // Sub-pass 3: Strip debug info.
  {
    StripDebugInfoPass strip_pass;
    strip_pass.SetMessageConsumer(consumer());
    Status status = strip_pass.Run(context());
    if (status == Status::Failure) return Status::Failure;
    if (status == Status::SuccessWithChange) changed = true;
    InvalidateAllAnalyses();
  }

  return changed ? Status::SuccessWithChange
                 : Status::SuccessWithoutChange;
}

Pass::Status ShaderOptPass::Process() {
  if (!context()->get_feature_mgr()->HasCapability(spv::Capability::Shader))
    return Status::SuccessWithoutChange;

  bool any_change = false;

  // Round 1.
  {
    std::vector<uint32_t> snapshot = SnapshotModule();
    Status round_status = RunOneRound();
    if (round_status == Status::Failure) {
      RestoreModule(snapshot);
      InvalidateAllAnalyses();
      return Status::Failure;
    }
    if (round_status == Status::SuccessWithChange) any_change = true;
    InvalidateAllAnalyses();
  }

  // Round 2.
  {
    std::vector<uint32_t> snapshot = SnapshotModule();
    Status round_status = RunOneRound();
    if (round_status == Status::Failure) {
      RestoreModule(snapshot);
      InvalidateAllAnalyses();
      return Status::Failure;
    }
    if (round_status == Status::SuccessWithChange) any_change = true;
    InvalidateAllAnalyses();
  }

  return any_change ? Status::SuccessWithChange
                    : Status::SuccessWithoutChange;
}

}  // namespace opt
}  // namespace spvtools
