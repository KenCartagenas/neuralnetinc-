#include <unordered_map>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include "data_prep.h"

std::unordered_map<std::string, int> tokenizeVocab() {
    std::unordered_map<std::string, int> vocab;
    vocab.insert({"UNK", 0});
    int count = 1;

    std::ifstream file("data/chat_data.csv");
    if(!file.is_open()) {
        std::cerr << "Could not open file" << std::endl; 
    }

    std::string line;
    while (std::getline(file, line))
    {
        if (line.empty())
        {
            break;
        }
        if (line.size() >= 3 &&
            (unsigned char)line[0] == 0xEF &&
            (unsigned char)line[1] == 0xBB &&
            (unsigned char)line[2] == 0xBF) 
        {
            line = line.substr(3); // skip BOM
        }
        std::stringstream ss(line);
        std::string field;
        std::getline(ss, field, ',');
        field += ' ';
        for (int i = 0; i < field.size(); i++)
        {
            std::string word;
            while(field[i] != ' ') {
                word += field[i];
                i++;
            }
            if(!vocab.count(word)) {
                vocab.insert({word, count});
                count++;
            }
        }
    }
    return vocab;
}

std::vector<std::vector<int>> vectorizeContexts(std::unordered_map<std::string, int> &vocab)
{
    std::vector<std::vector<int>> x;

    std::ifstream file("data/chat_data.csv");
    if(!file.is_open()) {
        std::cerr << "Could not open file" << std::endl; 
    }

    std::string line;
    while (std::getline(file, line))
    {
        std::vector<int> context(vocab.size(), 0);
        if (line.empty()) {
            break;
        }
        std::stringstream ss(line);
        std::string field;
        std::getline(ss, field, ',');
        field += ' ';
        for (int i = 0; i < field.size(); i++)
        {
            std::string word;
            while(field[i] != ' ') {
                word += field[i];
                i++;
            }
            if(vocab.count(word))
                context[vocab[word]] = 1;
        }
        x.push_back(context);
    }
    return x;
}

void getResponse(Data &data) {
    int count = 0;
    std::ifstream file("data/chat_data.csv");
    if(!file.is_open()) {
        std::cerr << "Could not open file" << std::endl; 
    }

    std::string line;
    while (std::getline(file, line))
    {
        if (line.empty())
        {
            break;
        }
        std::stringstream ss(line);
        std::string field;
        std::getline(ss, field, ',');
        std::getline(ss, field);
        if (!data.responses.count(field))
        {
            data.responses.insert({field, count});
            data.response_id.push_back(count);
            data.id_to_response.push_back(field);
            count++;
        }
        else {
            data.response_id.push_back(data.responses[field]);
        }
    }
}
