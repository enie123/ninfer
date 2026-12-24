#pragma once

// OpenAI Chat Completions wire adapter. Parsing produces one protocol envelope plus an executable
// GenerationRequest; response builders consume protocol-neutral GenerationOutcome values.

#include "serve/request.h"
#include "serve/request_json.h"
#include "serve/tool_stream_state.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

struct GenerationOutcome;

struct OpenAIChatRequest {
    std::string model;
    GenerationRequest generation;
    bool stream                 = false;
    bool include_usage          = false;
    bool output_tokens_explicit = false;
    // llama.cpp-compatible response observations. Final timings remain unconditional;
    // timings_per_token controls only cumulative timing snapshots on streamed output chunks.
    bool timings_per_token = false;
    bool return_progress   = false;
    // The choice that ends the reply also carries its generated tokens as token_ids.
    bool return_token_ids = false;
};

OpenAIChatRequest parse_chat_completion_request(const RequestJson& body,
                                                const RequestLimits& limits);

// NInfer extension: a Chat Completion whose conversation the client has serialized in the
// model's own format. "prompt" replaces "messages" and everything that describes how to render
// them. It is an array, in order, of
//   "text"                            tokenized by the server, each string on its own
//   [1, 2, 3]                         tokens, such as the token_ids of an earlier reply
//   {"type": "image", "id": "a", "width": 64, "height": 32,
//    "pixels": {"shared_memory": "ninfer-x", "offset": 0}}
//                                     raw RGB at the size the model sees. An id always stands for
//                                     the same pixels; without them, error 409 missing_image says
//                                     that they must be sent again
//   {"type": "cache_boundary"}        the context state here is worth keeping
// docs/serving.md describes the other fields.
OpenAIChatRequest parse_serialized_chat_request(const RequestJson& body,
                                                const RequestLimits& limits);

struct OpenAIChatResponseIdentity {
    std::string id;
    std::string model;
    std::int64_t created = 0;
};

OpenAIChatResponseIdentity make_openai_chat_response_identity(std::string model);
std::string make_chat_completion_response(const OpenAIChatResponseIdentity& identity,
                                          const GenerationOutcome& outcome,
                                          bool return_token_ids = false);

class OpenAIChatStream {
public:
    OpenAIChatStream(OpenAIChatResponseIdentity identity, bool include_usage,
                     bool timings_per_token = false, bool return_progress = false,
                     bool return_token_ids = false);

    std::string start();
    void note_start(const ninfer::GenerationStart& start);
    std::string initial_prompt_progress();
    std::string prompt_progress(const ninfer::PromptProgress& progress);
    void note_timing(const ninfer::GenerationTimingObservation& timing);
    std::string reasoning_delta(const std::string& text);
    std::string content_delta(const std::string& text);
    std::vector<std::string> tool_start(const ninfer::ToolCallStart& event);
    std::vector<std::string> tool_arguments(const ninfer::ToolArgumentsDelta& event);
    std::vector<std::string> tool_end(const ninfer::ToolCallEnd& event);
    std::vector<std::string> finish(const GenerationOutcome& outcome);

private:
    nlohmann::json live_timings_json() const;

    OpenAIChatResponseIdentity identity_;
    ToolStreamState tools_;
    std::string reasoning_;
    std::string content_;
    std::optional<ninfer::GenerationTimingObservation> live_timing_;
    std::uint32_t prompt_tokens_            = 0;
    std::uint32_t cached_tokens_            = 0;
    std::uint32_t last_progress_tokens_     = 0;
    std::uint64_t last_progress_elapsed_ns_ = 0;
    bool include_usage_                     = false;
    bool timings_per_token_                 = false;
    bool return_progress_                   = false;
    bool return_token_ids_                  = false;
    bool started_                           = false;
    bool admitted_                          = false;
    bool progress_started_                  = false;
    bool content_started_                   = false;
    bool finished_                          = false;
};

} // namespace ninfer::serve
