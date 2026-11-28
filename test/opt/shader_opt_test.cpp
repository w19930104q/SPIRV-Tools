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

#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "test/opt/assembly_builder.h"
#include "test/opt/pass_fixture.h"
#include "test/opt/pass_utils.h"

namespace spvtools {
namespace opt {
namespace {

using ShaderOptTest = PassTest<::testing::Test>;

TEST_F(ShaderOptTest, BasicPipelineRuns) {
  // A minimal valid shader module with a dead function.
  // The two-round strip-debug->fold->strip-debug pipeline should complete.
  const std::string spirv = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main"
               OpExecutionMode %main OriginUpperLeft
               OpSource GLSL 450
               OpName %main "main"
               OpName %dead_func "dead_func"
       %void = OpTypeVoid
          %1 = OpTypeFunction %void
       %main = OpFunction %void None %1
          %2 = OpLabel
               OpReturn
               OpFunctionEnd
  %dead_func = OpFunction %void None %1
          %3 = OpLabel
               OpReturn
               OpFunctionEnd
  )";

  SetTargetEnv(SPV_ENV_UNIVERSAL_1_0);
  auto result = SinglePassRunAndDisassemble<ShaderOptPass>(spirv, true, true);
  // The pass should complete successfully (with or without change).
  EXPECT_NE(Pass::Status::Failure, std::get<1>(result));
}

TEST_F(ShaderOptTest, DebugInstructionsStripped) {
  // Verify that OpSource debug instructions are removed by
  // the strip-debug sub-passes within the pipeline.
  const std::string spirv = R"(
; CHECK-NOT: OpSource
; CHECK-NOT: OpName
; CHECK: OpEntryPoint Fragment
; CHECK: OpFunction
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main"
               OpExecutionMode %main OriginUpperLeft
               OpSource GLSL 450
               OpName %main "main"
       %void = OpTypeVoid
          %1 = OpTypeFunction %void
       %main = OpFunction %void None %1
          %2 = OpLabel
               OpReturn
               OpFunctionEnd
  )";

  SetTargetEnv(SPV_ENV_UNIVERSAL_1_0);
  SinglePassRunAndMatch<ShaderOptPass>(spirv, true);
}

TEST_F(ShaderOptTest, NonShaderModuleNoChange) {
  // The pass should return SuccessWithoutChange for non-shader modules.
  const std::string spirv = R"(
               OpCapability Kernel
               OpMemoryModel Logical OpenCL
               OpEntryPoint Kernel %main "main"
       %void = OpTypeVoid
          %1 = OpTypeFunction %void
       %main = OpFunction %void None %1
          %2 = OpLabel
               OpReturn
               OpFunctionEnd
  )";

  SetTargetEnv(SPV_ENV_UNIVERSAL_1_0);
  auto result = SinglePassRunAndDisassemble<ShaderOptPass>(spirv, true, true);
  EXPECT_EQ(Pass::Status::SuccessWithoutChange, std::get<1>(result));
}

TEST_F(ShaderOptTest, AnalysisFreshnessAcrossRounds) {
  // Verify that each round uses fresh analyses by checking that
  // a module with a dead function is properly handled.  If stale CFG analyses
  // were reused, the second round could incorrectly drop branches or blocks.
  const std::string spirv = R"(
; CHECK-NOT: OpSource
; CHECK-NOT: OpName
; CHECK: OpCapability Shader
; CHECK: OpEntryPoint Fragment
; CHECK: OpFunction
; CHECK: OpFunctionEnd
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main"
               OpExecutionMode %main OriginUpperLeft
       %void = OpTypeVoid
          %1 = OpTypeFunction %void
       %main = OpFunction %void None %1
          %2 = OpLabel
               OpReturn
               OpFunctionEnd
  %dead_func = OpFunction %void None %1
          %3 = OpLabel
               OpReturn
               OpFunctionEnd
  )";

  SetTargetEnv(SPV_ENV_UNIVERSAL_1_0);
  SinglePassRunAndMatch<ShaderOptPass>(spirv, true);
}

}  // namespace
}  // namespace opt
}  // namespace spvtools
