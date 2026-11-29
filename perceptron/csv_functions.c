#include "csv_functions.h"              // funções prontas tiradas do github: https://github.com/manoharmukku/multilayer-perceptron-in-c

void read_csv(const char* filename, int rows, int cols, double** data) {
    FILE* fp = fopen(filename, "r");
    if (NULL == fp) {
        printf("Error opening %s file. Make sure you mentioned the file path correctly\n", filename);
        exit(0);
    }
    char* line = (char*)malloc(MAX_LINE_SIZE * sizeof(char));
    int i, j;
    for (i = 0; fgets(line, MAX_LINE_SIZE, fp) && i < rows; i++) {
        char* tok = strtok(line, ",\n");
        for (j = 0; tok && j < cols; j++) {
            data[i][j] = atof(tok);
            tok = strtok(NULL, ",\n");
        }
    }
    free(line);
    fclose(fp);
}

void write_csv(const char* filename, int rows, int cols, double** data) {
    FILE* fp = fopen(filename, "w");
    if (NULL == fp) {
        printf("Cannot create/open file %s. Make sure you have permission to create/open a file in the directory\n", filename);
        exit(0);
    }
    int i;
    for (i = 1; i <= cols-1; i++)
        fprintf(fp, "Node %d output,", i);
    fprintf(fp, "Node %d output\n", cols);

    int j;
    for (i = 0; i < rows; i++) {
        for (j = 0; j <= cols-2; j++) {
            fprintf(fp, "%lf,", data[i][j]);
        }
        fprintf(fp, "%lf\n", data[i][cols-1]);
    }
    fclose(fp);
}