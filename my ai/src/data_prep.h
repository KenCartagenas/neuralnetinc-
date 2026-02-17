#pragma once
#include <unordered_map>
#include <vector>
#include <string>

struct Data {
    std::unordered_map<std::string, int> vocab;
    std::vector<std::vector<int>> contexts;
    std::unordered_map<std::string, int> responses;
    std::vector<int> response_id;
    std::vector<std::string> id_to_response;
};

std::unordered_map<std::string, int> tokenizeVocab();
std::vector<std::vector<int>> vectorizeContexts(std::unordered_map<std::string, int> &vocab);
void getResponse(Data &data);