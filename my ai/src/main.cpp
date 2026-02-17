#include "data_prep.h"
#include "train.h"
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>

int main()
{
    Data data;
    data.vocab = tokenizeVocab();
    data.contexts = vectorizeContexts(data.vocab);
    getResponse(data);
    std::vector<std::vector<float>> W = trainAI(data);
    // for (int i = 0; i < W.size(); i++)
    //{
    //     auto it = std::find_if(data.vocab.begin(), data.vocab.end(), [i](const auto& pair) { return pair.second == i; });
    //     std::cout << it->first << " ";
    //     for (int j = 0; j < W[0].size(); j++)
    //     {
    //         std::cout << W[i][j] << " ";
    //     }
    //     std::cout << std::endl;
    // }
    while (true)
    {
        std::string n;
        std::vector<int> m(data.vocab.size(), 0);
        std::cout << "Enter: ";
        getline(std::cin, n);
        if (n == "quit")
        {
            break;
        }
        
        for (int i = 0; i < n.size(); i++)
        {
            std::string word;
            while (n[i] != ' ')
            {
                word += n[i];
                i++;
            }
            if (!data.vocab.count(word))
            {
                m[0] = 1;
            }
            else
            {
                m[data.vocab[word]] = 1;
            }
        }
        std::vector<float> scores(data.responses.size(), 0.0f);
        std::vector<float> probs(data.responses.size(), 0.0f);
        for (int i = 0; i < data.responses.size(); i++)
        {
            float sum = 0.0f;
            for (int j = 0; j < data.vocab.size(); j++)
            {
                sum += m[j] * W[j][i];
            }
            scores[i] = sum;
        }
        //for (auto score : scores)
        //{
        //    std::cout << score << std::endl;
        //}

        float max_score = scores[0];
        for (int i = 1; i < scores.size(); i++)
        {
            if (scores[i] > max_score)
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
        //std::cout << "softmax\n";
        //for (auto prob : probs)
        //{
        //    std::cout << prob << std::endl;
        //}
        float max_prob = probs[0];
        for (int i = 1; i < probs.size(); i++)
        {
            if (probs[i] > max_prob)
                max_prob = probs[i];
        }
        auto it = std::find(probs.begin(), probs.end(), max_prob);
        std::cout << data.id_to_response[it - probs.begin()] << std::endl;
    }
}