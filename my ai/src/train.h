#pragma once
#include <vector>
#include "data_prep.h"

std::vector<std::vector<float>> trainAI(Data &data);
void initialize_weights(std::vector<std::vector<float>> &W, Data &data);
void getScores(std::vector<std::vector<float>> &W, std::vector<float> &scores, Data &data, int k);
void softmax(std::vector<float> &scores, std::vector<float> &probs);
void update(std::vector<float> &d_scores, std::vector<std::vector<float>> &W, Data &data, int k);