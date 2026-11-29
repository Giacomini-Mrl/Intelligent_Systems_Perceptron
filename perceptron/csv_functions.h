#ifndef CSV_H
#define CSV_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LINE_SIZE 4096

void read_csv(const char*, int, int, double**);

void write_csv(const char*, int, int, double**);

#endif
