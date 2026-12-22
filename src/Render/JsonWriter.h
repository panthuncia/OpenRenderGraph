#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <string>
#include <string_view>

namespace org {

// Minimal JSON writing: ORG has no JSON dependency.
inline void AppendEscaped(std::string& out, std::string_view text) {
    out += '"';
    for (const char character : text) {
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(character) < 0x20) {
                char escaped[8];
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(character)));
                out += escaped;
            } else out += character;
        }
    }
    out += '"';
}

class JsonWriter {
public:
    std::string out;
    void BeginObject() { Separate(); out += '{'; m_first = true; }
    void EndObject() { out += '}'; m_first = false; }
    void BeginArray() { Separate(); out += '['; m_first = true; }
    void EndArray() { out += ']'; m_first = false; }
    void Key(std::string_view key) { Separate(); AppendEscaped(out, key); out += ':'; m_first = true; }
    void WriteString(std::string_view value) { Separate(); AppendEscaped(out, value); }
    void WriteNumber(uint64_t value) { Separate(); out += std::to_string(value); }
    void WriteSigned(int64_t value) { Separate(); out += std::to_string(value); }
    // A value JSON has no number for goes in as a string.
    void WriteFloat(double value) {
        Separate();
        if (std::isfinite(value)) out += std::format("{:.9g}", value);
        else out += std::isnan(value) ? "\"nan\"" : value > 0 ? "\"inf\"" : "\"-inf\"";
    }
    // Ends a value of a file with one value per line.
    void NextLine() { out += '\n'; m_first = true; }
    void WriteRaw(std::string_view json) { Separate(); out += json; }
    void WriteBool(bool value) { Separate(); out += value ? "true" : "false"; }
    void WriteNull() { Separate(); out += "null"; }
    // Writes UINT32_MAX as null. It means no batch, no pass, or the whole frame.
    void WriteIndex(uint32_t value) { if (value == UINT32_MAX) WriteNull(); else WriteNumber(value); }
private:
    void Separate() {
        if (!m_first) out += ',';
        m_first = false;
    }
    bool m_first = true;
};

}  // namespace org
