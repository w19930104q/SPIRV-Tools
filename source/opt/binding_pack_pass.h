// Copyright (c) 2026 GitHub Inc.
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

#ifndef SOURCE_OPT_BINDING_PACK_PASS_H_
#define SOURCE_OPT_BINDING_PACK_PASS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

class BindingPackPass : public Pass {
 public:
  struct Spec {
    uint32_t descriptor_set;
    std::vector<std::string> resource_names;
    bool consumer_reflect = true;
    bool consumer_spirv = true;
  };

  explicit BindingPackPass(const std::string& spec_str);

  const char* name() const override { return "binding-pack"; }
  Status Process() override;

  static std::optional<Spec> ParseSpec(const std::string& spec_str);

 private:
  Spec spec_;
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_BINDING_PACK_PASS_H_
