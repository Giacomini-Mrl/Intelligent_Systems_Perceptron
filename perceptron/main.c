#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>
#include "perceptron.h"
#include "csv_functions.h"

char* create_output_filename(const char* filename){
    const char* base = strrchr(filename, '/');
    base = base ? base + 1 : filename;
    const char* ext = strrchr(base, '.');
    size_t len = strlen(filename);

    if (ext && strcmp(ext, ".csv") == 0){ // Remove a extensão .csv
        len = (size_t)(ext - filename);
    }
    const char suffix[] = "_out.csv";
    char* output_filename = malloc(len + sizeof(suffix));

    if (!output_filename) return NULL;
    memcpy(output_filename, filename, len);
    memcpy(output_filename + len, suffix, sizeof(suffix));
    return output_filename;
}

int main(int argc, char** argv){
    if (argc < 7) {
        printf("Use: %s <file.csv> <lines> <columns> <epochs> <neurons> <learning_rate>\n", argv[0]);
        return 1;
    }
    srand(time(NULL));

    const char* filename = argv[1];
    int rows = atoi(argv[2]);
    int cols = atoi(argv[3]);
    unsigned int epochs = (unsigned int)atoi(argv[4]);
    unsigned int neurons = (unsigned int)atoi(argv[5]);
    double learning_rate = atof(argv[6]);
    int n_inputs = cols - 1;

    double** data = malloc(rows * sizeof(double*));
    for (int i = 0; i < rows; i++) {
        data[i] = calloc(cols, sizeof(double));
    }

    read_csv(filename, rows, cols, data);

    double** X = malloc(rows * sizeof(double*));
    bool** y = malloc(rows * sizeof(bool*));

    for (int i = 0; i < rows; i++){
        X[i] = data[i];
        y[i] = malloc(neurons * sizeof(bool));
        for (unsigned int k = 0; k < neurons; k++){
            y[i][k] = (data[i][cols - 1] != 0.0);
        }
        y[i][0] = (data[i][cols - 1] != 0.0);
    }

    int* errors = calloc(epochs, sizeof(int));

    layer* layer = layer_create(n_inputs, neurons, learning_rate);
    layer_trian(layer, X, (const bool**)y, rows, epochs, errors);

    printf("Errors per epoch:\n");
    for (unsigned int e = 0; e < epochs; e++){
        printf("Epoch %u: %d errors\n", e + 1, errors[e]);
        if (errors[e] == 0) break;
    }

    int correct = 0;
    bool* output = malloc(neurons * sizeof(bool));

    double** predictions = malloc(rows * sizeof(double*));

    for (int i = 0; i < rows; i++){
        predictions[i] = calloc(neurons, sizeof(double));
    }
    for (int i = 0; i < rows; i++){
        classificate(layer, X[i], output);
        for (unsigned int k = 0; k < neurons; k++) {
            predictions[i][k] = output[k] ? 1.0 : 0.0;
        }
        if (output[0] == y[i][0]) correct++;
    }
    printf("\nAccuracy: %d/%d (%.2f%%)\n", correct, rows, (100.0 * correct) / rows);

    char* output_filename = create_output_filename(filename);
    if (output_filename){
        write_csv(output_filename, rows, neurons, predictions);

        printf("Predictions saved to: %s\n", output_filename);

        free(output_filename);
    }

    for (int i = 0; i < rows; i++){
        free(data[i]);
        free(y[i]);
    }
    free(data);
    free(X);
    free(y);
    free(errors);
    layer_kill(layer);
    free(output);

    for (int i = 0; i < rows; i++){
        free(predictions[i]);
    }
    free(predictions);

    return 0;
}