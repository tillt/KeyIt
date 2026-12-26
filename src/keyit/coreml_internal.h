//
//  coreml_internal.h
//  KeyIt
//
//  Created by Till Toenshoff on 10.02.26.
//  Copyright © 2026 Till Toenshoff. All rights reserved.
//
#pragma once

#include "keyit/keyit.h"

#include <memory>
#include <vector>

namespace keyit {

// One estimate shares a model across all its windows and section votes.
class KeynetCoreMLSession {
public:
    explicit KeynetCoreMLSession(const KeyitConfig& config);
    ~KeynetCoreMLSession();

    bool predict(const std::vector<float>& input_nchw,
                 std::vector<float>* logits,
                 std::string* error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace keyit
