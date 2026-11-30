#include "perceptron.h"

double relu(perceptron* perceptron, const double *entry){    // relu
    double actv = perceptron->inner_product(perceptron, entry);
    if(actv > 0){
        return actv;
    }
    return 0;
}

double step(perceptron* perceptron, const double *entry){    // relu
    double actv = perceptron->inner_product(perceptron, entry);
    if(actv >= 0){
        return 1;
    }
    return 0;
}

double product(perceptron* perceptron, const double *entry){  // "ALGEBRA LINEAR!"
    double sum = 0.0;
    for(unsigned int i=0; i<perceptron->n_inputs; i++){   // w1*x1 + w2*x2 + ... + wn*xn
        sum += perceptron->weights[i] * entry[i]; 
    }
    return (sum + perceptron->bias);
}

void perceptron_create(perceptron* perceptron, unsigned int n_inputs, double eta){
    perceptron->n_inputs = n_inputs;   // inicialização das variaveis do perceptron
    perceptron->eta = eta;
    perceptron->bias = (double)rand()/ RAND_MAX;   // aleatorio
    perceptron->weights = calloc(perceptron->n_inputs, sizeof(double));   // cria com tudo zerado

    for(unsigned int i=0; i<perceptron->n_inputs; i++){  // inializa com pesos aleatorios
        perceptron->weights[i] = (double)rand() / RAND_MAX + 1;
    }

    perceptron->inner_product = product;
    perceptron->activation_function = step;
}   

layer* layer_create(unsigned int n_inputs, unsigned int n, double eta){
    layer* Layer = malloc(sizeof(layer));   // aloca 1 camada
    Layer->n_inputs = n_inputs;
    Layer->n = n;
    Layer->perceptrons = malloc(Layer->n * sizeof(perceptron)); // aloca n perceptrons
    

    for(unsigned int i=0; i<Layer->n; i++){
        perceptron_create(&Layer->perceptrons[i], Layer->n_inputs, eta);
    }
    return Layer;
}

void perceptron_kill(perceptron* perceptron){
    free(perceptron->weights);
}

void layer_kill(layer* layer){
    for(unsigned int i=0; i<layer->n; i++){
        perceptron_kill(&layer->perceptrons[i]);   // libera o i-esimo percept
    }
    free(layer->perceptrons);
    free(layer);
}           


void classificate(layer* layer, const double* entry, bool* output){
    for(unsigned int i=0; i<layer->n; i++){
        perceptron* perceptron = &layer->perceptrons[i];   // passa todos os neuronios pela ativaçao
        output[i] = perceptron->activation_function(perceptron, entry); 
    }
} 

void layer_trian(layer* layer, double** x, const bool** y, unsigned int n_samples, unsigned int epochs, int* historic_errors){
    bool* output = calloc(layer->n, sizeof(bool));

    for(unsigned int i=0; i<epochs; i++){   // para todas as epocas
        int epoch_err = 0;
        for(unsigned int j=0; j<n_samples; j++){  // para todas as entradas 
            classificate(layer, x[j], output);
            for(unsigned int k=0; k<layer->n; k++){  // para todos as previsoes
                int target = y[j][k] ? 1 : 0;
                int pred = output[k] ? 1 : 0;
                int error = target - pred;

                if(error){  // se ta errado, entao aprende hehe
                    epoch_err++;
                    perceptron *perceptron = &layer->perceptrons[k];

                    for(unsigned int l=0; l<layer->n_inputs; l++){  // atualiza os pesos
                        perceptron->weights[l] += perceptron->eta * error * x[j][l];    
                    }
                    perceptron->bias += perceptron->eta * error;    // atualiza o bias
                }
            }
        }
        if(historic_errors){
            historic_errors[i] = epoch_err;
        }
        if(!epoch_err){
            break;
        }
    }
    free(output);
}





