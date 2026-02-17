#include "train.h"
#include <random>
#include <string>
#include <iostream>

void initialize_weights(std::vector<std::vector<float>> &W, Data &data)
{
    float limit = std::sqrt(6.0f / (data.contexts.size() + data.responses.size()));
    static std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> dist(-limit, limit);

    for (int i = 0; i < data.vocab.size(); i++)
    {
        std::vector<float> m(data.responses.size(), 0);
        W.push_back(m);
    }
    
    for (int i = 0; i < data.vocab.size(); ++i) {
        for (int j = 0; j < data.responses.size(); ++j) {
            W[i][j] = dist(gen);
        }
    }
}

void getScores(std::vector<std::vector<float>> &W, std::vector<float> &scores, Data &data, int k) {
    for (int i = 0; i < data.responses.size(); i++)
    {
        float sum = 0.0f;
        for(int j = 0; j < data.vocab.size(); j++) {
            sum += data.contexts[k][j] * W[j][i];
        }
        scores[i] = sum;
    }
}

void softmax(std::vector<float> &scores, std::vector<float> &probs) {
    float max_score = scores[0];
    for(int i = 1; i < scores.size(); i++) {
        if(scores[i] > max_score)
            max_score = scores[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < scores.size(); i++)
    {
        probs[i] = exp(scores[i] - max_score);
        sum += probs[i];
    }
    for (int i = 0; i < probs.size(); i++)
    {
        probs[i] /= sum;
    }
}

void update(std::vector<float> &d_scores, std::vector<std::vector<float>> &W, Data &data, int k) {
    float learning_rate = 0.05;
    for (int i = 0; i < data.vocab.size(); i++)
    {
        if (data.contexts[k][i] == 0) {
            continue;
        }
        for (int j = 0; j < data.responses.size(); j++) {
            W[i][j] -= learning_rate * d_scores[j];
        }
    }
}

std::vector<std::vector<float>> trainAI(Data &data)
{
    std::vector<std::vector<float>> W;
    initialize_weights(W, data);
    int epoch = 100;

    for (int i = 0; i < W.size(); i++)
    {
        for (int j = 0; j < W[0].size(); j++)
        {
            std::cout << W[i][j] << " ";
        }
        std::cout << std::endl;
    }
    for (int i = 0; i < epoch; i++)
    {
        float loss = 0.0f;
        for (int j = 0; j < data.contexts.size(); j++)
        {
            std::vector<float> scores(data.responses.size(), 0);
            std::vector<float> prob(data.responses.size(), 0);
            getScores(W, scores, data, j);
            softmax(scores, prob);
            loss += -log(prob[data.response_id[j]]);
            std::vector<float> d_scores = prob;
            d_scores[data.response_id[j]] -= 1.0f;
            update(d_scores, W, data, j);
        }
        std::cout << loss / data.contexts.size() << std::endl;
    }
    return W;
}