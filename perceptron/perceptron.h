#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include <stdbool.h>
#include <stdlib.h>
#include <time.h>
#include <stdio.h>

typedef struct perceptron{
    unsigned int n_inputs;   // quant de entradas do neuronio
    double* weights;         // vetor de pesos do neuronio
    double bias;             // bias = vies -> offset
    double eta;              // learning rate do gradient descent 
    
    double (*activation_function)(struct perceptron*, const double *entry);  // ponteiro pra função de ativação
    double (*inner_product)(struct perceptron*, const double *entry);      // ponteiro pra função de produto escalar/ soma ponderada dos pesos
} perceptron;

typedef struct layer{
    unsigned int n_inputs;    // quantidade de entradas
    unsigned int n;           // numero de neuronios
    perceptron* perceptrons;  // vetor para os neuronios
} layer;


void perceptron_create(perceptron* perceptron, unsigned int n_inputs, double eta);   // cria o neuronio
void perceptron_kill(perceptron* perceptron);    // mata ele (F)

layer* layer_create(unsigned int n_inputs, unsigned int n, double eta);    // cria a camada  
void layer_kill(layer* layer);                // mata a camada                           
void classificate(layer* layer, const double* entry, bool* output);   // 
void layer_trian(layer* layer, double** x, const bool** y, unsigned int n_samples, unsigned int epochs, int* errors);

#endif