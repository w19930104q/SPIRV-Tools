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

#include "source/opt/binding_pack_pass.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "source/opt/decoration_manager.h"
#include "source/opt/def_use_manager.h"
#include "source/opt/instruction.h"
#include "source/opt/ir_context.h"
#include "source/util/string_utils.h"
#include "spirv/unified1/spirv.h"

namespace spvtools {
namespace opt {

namespace {

constexpr char kConsumerReflect[] = "reflect";
constexpr char kConsumerSpirv[] = "spirv";

std::string TrimWhitespace(const std::string& s) {
  size_t start = 0;
  while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) ++start;
  size_t end = s.size();
  while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
  return s.substr(start, end - start);
}

bool ParseConsumer(const std::string& token, bool* reflect, bool* spirv) {
  std::string t = TrimWhitespace(token);
  if (t == kConsumerReflect) {
    *reflect = true;
    return true;
  }
  if (t == kConsumerSpirv) {
    *spirv = true;
    return true;
  }
  return false;
}

bool ParseConsumers(const std::string& consumer_part, bool* reflect,
                    bool* spirv) {
  *reflect = false;
  *spirv = false;
  if (consumer_part.empty()) return false;

  const char* eq = std::strchr(consumer_part.c_str(), '=');
  if (!eq) return false;
  std::string key(consumer_part.c_str(), eq - consumer_part.c_str());
  if (TrimWhitespace(key) != "consumer") return false;

  std::string values(eq + 1);
  size_t pos = 0;
  while (pos < values.size()) {
    size_t next = values.find('|', pos);
    std::string token = (next == std::string::npos)
                            ? values.substr(pos)
                            : values.substr(pos, next - pos);
    if (!ParseConsumer(token, reflect, spirv)) return false;
    if (next == std::string::npos) break;
    pos = next + 1;
  }
  return *reflect || *spirv;
}

}  // namespace

BindingPackPass::BindingPackPass(const std::string& spec_str) {
  auto parsed = ParseSpec(spec_str);
  assert(parsed && "BindingPackPass: invalid spec string");
  spec_ = std::move(*parsed);
}

std::optional<BindingPackPass::Spec> BindingPackPass::ParseSpec(
    const std::string& spec_str) {
  Spec spec;
  spec.consumer_reflect = true;
  spec.consumer_spirv = true;

  std::vector<std::string> parts;
  {
    size_t pos = 0;
    while (pos < spec_str.size()) {
      size_t next = spec_str.find(';', pos);
      parts.push_back(spec_str.substr(pos, next - pos));
      if (next == std::string::npos) break;
      pos = next + 1;
    }
  }

  bool set_parsed = false;
  bool consumer_parsed = false;

  for (const auto& part : parts) {
    std::string trimmed = TrimWhitespace(part);
    if (trimmed.empty()) continue;

    if (utils::starts_with(trimmed, "set")) {
      if (set_parsed) return std::nullopt;
      const char* p = trimmed.c_str();
      p += 3;  // skip "set"
      char* end = nullptr;
      long ds = std::strtol(p, &end, 10);
      if (end == p || ds < 0) return std::nullopt;
      spec.descriptor_set = static_cast<uint32_t>(ds);
      p = end;
      if (*p != ':') return std::nullopt;
      ++p;
      if (*p != '{') return std::nullopt;
      ++p;
      std::string current;
      while (*p && *p != '}') {
        if (*p == ',') {
          spec.resource_names.push_back(TrimWhitespace(current));
          current.clear();
        } else {
          current += *p;
        }
        ++p;
      }
      if (!current.empty()) {
        spec.resource_names.push_back(TrimWhitespace(current));
      }
      if (*p != '}') return std::nullopt;
      set_parsed = true;
    } else if (utils::starts_with(trimmed, "consumer")) {
      if (consumer_parsed) return std::nullopt;
      if (!ParseConsumers(trimmed, &spec.consumer_reflect,
                          &spec.consumer_spirv)) {
        return std::nullopt;
      }
      consumer_parsed = true;
    } else {
      return std::nullopt;
    }
  }

  if (!set_parsed || spec.resource_names.empty()) return std::nullopt;

  return spec;
}

Pass::Status BindingPackPass::Process() {
  // Step 1: Build a map from OpName string -> result ID.
  std::unordered_set<std::string> name_set(spec_.resource_names.begin(),
                                           spec_.resource_names.end());
  std::unordered_map<std::string, uint32_t> name_to_id;
  std::unordered_map<uint32_t, std::string> id_to_name;

  for (auto& inst : context()->module()->debugs2()) {
    if (inst.opcode() == spv::Op::OpName) {
      std::string name = inst.GetInOperand(1).AsString();
      if (name_set.count(name)) {
        uint32_t id = inst.GetSingleWordInOperand(0);
        name_to_id[name] = id;
        id_to_name[id] = name;
      }
    }
  }

  // Step 2: Find all OpVariable with correct descriptor set, binding
  // decoration, and a name matching the spec.
  struct VarInfo {
    Instruction* var;
    Instruction* binding_deco;
    std::string name;
    uint32_t current_binding;
  };

  std::vector<VarInfo> vars;
  auto* deco_mgr = context()->get_decoration_mgr();

  for (auto& inst : context()->module()->types_values()) {
    if (inst.opcode() != spv::Op::OpVariable &&
        inst.opcode() != spv::Op::OpUntypedVariableKHR)
      continue;

    uint32_t var_id = inst.result_id();
    auto it = id_to_name.find(var_id);
    if (it == id_to_name.end()) continue;

    const std::string& var_name = it->second;
    if (!name_set.count(var_name)) continue;

    bool has_correct_set = false;
    Instruction* binding_deco = nullptr;
    uint32_t current_binding = 0;

    for (auto* deco : deco_mgr->GetDecorationsFor(var_id, false)) {
      auto d = static_cast<spv::Decoration>(deco->GetSingleWordInOperand(1));
      if (d == spv::Decoration::DescriptorSet) {
        if (deco->GetSingleWordInOperand(2) == spec_.descriptor_set) {
          has_correct_set = true;
        }
      }
      if (d == spv::Decoration::Binding) {
        binding_deco = deco;
        current_binding = deco->GetSingleWordInOperand(2);
      }
    }

    if (has_correct_set && binding_deco) {
      vars.push_back({&inst, binding_deco, var_name, current_binding});
    }
  }

  if (vars.empty()) return Status::SuccessWithoutChange;

  // Step 3: Compute target binding for each variable.
  // Variables named in the spec get bindings based on their position among
  // still-present spec names. Variables in the same set but not named in
  // the spec are assigned bindings after all spec-named variables, sorted
  // by their current binding number, to avoid conflicts.
  std::map<std::string, uint32_t> name_to_target_binding;
  {
    uint32_t binding_counter = 0;
    // First, assign bindings to spec-named variables that exist.
    for (const auto& name : spec_.resource_names) {
      if (name_to_id.count(name)) {
        name_to_target_binding[name] = binding_counter++;
      }
    }
    // Then collect variables in this set not named in the spec.
    std::vector<VarInfo> non_spec_vars;
    auto* deco_mgr2 = context()->get_decoration_mgr();
    for (auto& inst : context()->module()->types_values()) {
      if (inst.opcode() != spv::Op::OpVariable &&
          inst.opcode() != spv::Op::OpUntypedVariableKHR)
        continue;
      uint32_t var_id = inst.result_id();
      // Skip variables already matched to spec names.
      auto name_it = id_to_name.find(var_id);
      if (name_it != id_to_name.end() &&
          name_set.count(name_it->second))
        continue;
      // Check if this variable is in the target descriptor set.
      bool in_target_set = false;
      uint32_t cur_binding = 0;
      for (auto* deco : deco_mgr2->GetDecorationsFor(var_id, false)) {
        auto d = static_cast<spv::Decoration>(deco->GetSingleWordInOperand(1));
        if (d == spv::Decoration::DescriptorSet) {
          if (deco->GetSingleWordInOperand(2) == spec_.descriptor_set)
            in_target_set = true;
        }
        if (d == spv::Decoration::Binding) {
          cur_binding = deco->GetSingleWordInOperand(2);
        }
      }
      if (in_target_set) {
        non_spec_vars.push_back({&inst, nullptr, "", cur_binding});
        // Resolve the binding decoration pointer for later update.
        for (auto* deco : deco_mgr2->GetDecorationsFor(var_id, false)) {
          auto d = static_cast<spv::Decoration>(deco->GetSingleWordInOperand(1));
          if (d == spv::Decoration::Binding) {
            non_spec_vars.back().binding_deco = deco;
            break;
          }
        }
      }
    }
    // Sort non-spec variables by current binding, then assign.
    std::sort(non_spec_vars.begin(), non_spec_vars.end(),
              [](const VarInfo& a, const VarInfo& b) {
                return a.current_binding < b.current_binding;
              });
    for (auto& nsv : non_spec_vars) {
      // Find or create a name entry for this variable.
      // Use a sentinel key derived from result_id.
      std::string key = "__nonspec_" + std::to_string(nsv.var->result_id());
      name_to_target_binding[key] = binding_counter++;
      // Also add to vars for processing in Step 4.
      nsv.name = key;
      vars.push_back(nsv);
    }
  }

  // Step 4: Apply new bindings.
  bool modified = false;
  for (auto& var_info : vars) {
    auto target_it = name_to_target_binding.find(var_info.name);
    if (target_it == name_to_target_binding.end()) continue;

    uint32_t target_binding = target_it->second;
    if (var_info.current_binding != target_binding) {
      var_info.binding_deco->SetOperand(2, {target_binding});
      modified = true;
    }
  }

  // Step 5: NonSemantic reflection instruction update.
  // When consumer_reflect is set, scan NonSemantic extended instructions
  // that reference the updated variables and fix up any stale binding
  // literal operands embedded in those instructions.
  if (spec_.consumer_reflect && modified) {
    // Map from variable result ID -> new binding value for variables
    // whose binding actually changed.
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>>
        var_to_binding_change;  // id -> (old_binding, new_binding)
    for (auto& var_info : vars) {
      auto target_it = name_to_target_binding.find(var_info.name);
      if (target_it != name_to_target_binding.end() &&
          var_info.current_binding != target_it->second) {
        var_to_binding_change[var_info.var->result_id()] =
            std::make_pair(var_info.current_binding, target_it->second);
      }
    }

    std::unordered_set<uint32_t> non_semantic_sets;
    for (auto& inst : context()->module()->ext_inst_imports()) {
      const std::string ext_name = inst.GetInOperand(0).AsString();
      if (utils::starts_with(ext_name, "NonSemantic.")) {
        non_semantic_sets.insert(inst.result_id());
      }
    }

    if (!non_semantic_sets.empty()) {
      context()->module()->ForEachInst(
          [&](Instruction* inst) {
            if (!spvIsExtendedInstruction(inst->opcode())) return;
            uint32_t set_id = inst->GetSingleWordInOperand(0);
            if (!non_semantic_sets.count(set_id)) return;

            // Check if any ID operand references one of our updated variables.
            uint32_t old_binding = 0;
            uint32_t new_binding = 0;
            bool references_updated_var = false;
            for (uint32_t i = 1; i < inst->NumInOperands(); ++i) {
              const auto& op = inst->GetInOperand(i);
              if (op.type == SPV_OPERAND_TYPE_ID) {
                for (const auto& w : op.words) {
                  auto it = var_to_binding_change.find(w);
                  if (it != var_to_binding_change.end()) {
                    references_updated_var = true;
                    old_binding = it->second.first;
                    new_binding = it->second.second;
                    break;
                  }
                }
              }
              if (references_updated_var) break;
            }
            if (!references_updated_var) return;

            // Scan literal operands after the variable ID reference and
            // replace any literal that equals the old binding value with
            // the new binding value.
            for (uint32_t i = 0; i < inst->NumInOperands(); ++i) {
              const auto& op = inst->GetInOperand(i);
              if (spvIsIdType(static_cast<spv_operand_type_t>(op.type)))
                continue;
              // This is a literal operand. Check if any word matches the
              // old binding value.
              for (uint32_t k = 0; k < op.words.size(); ++k) {
                if (op.words[k] == old_binding) {
                  Operand::OperandData new_words = op.words;
                  new_words[k] = new_binding;
                  inst->SetOperand(i, std::move(new_words));
                }
              }
            }
          },
          true);
    }
  }

  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

}  // namespace opt
}  // namespace spvtools
