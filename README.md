# Intelligent Systems: Perceptron

## How to compile:

*gcc -std=c11 -Wall -Wextra -Wpedantic -O2 main.c perceptron.c csv_functions.c -o perceptron*

## How to run:

```bash
gcc -std=c11 -Wall -Wextra -Wpedantic -O2 main.c perceptron.c csv_functions.c -o perceptron
``` 

Follow a table with some examples the parameters fixed with *epochs = 100*, *neurons = 1* and *learning_rate = 0.1*:

| Run | Executable Dataset Rows Columns Epochs Neurons Learning_Rate 
|---:|------:---:---:---:---:
| 1 | ./perceptron and.csv 4 3 100 1 0.1 
| 2 | ./perceptron xor.csv 4 3 100 1 0.1 
| 3 | ./perceptron gaussian_blobs.csv 500 3 100 1 0.1 
| 4 | ./perceptron gaussian_overlap.csv 500 3 100 1 0.1 
| 5 | ./perceptron gaussian_quantiles.csv 500 3 100 1  0.1 
| 6 | ./perceptron moons.csv 500 3 100 1 0.1 
| 7 | ./perceptron circles.csv 500 3 100 1 0.1 
| 8 | ./perceptron random_classification.csv 500 3 100  1  0.1 
| 9 | ./perceptron breast_cancer.csv 569 31 100 1 0.1 
| 10 | ./perceptron wine_binary.csv 178 14 100 1 0.1 
| 11 | ./perceptron ionosphere.csv 351 35 100 1 0.1 

The 8th firsts are all two dimensional datasets, the others came from UCI Machine Learning Repository:

breast_cancer.csv: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
wine_binary.csv: https://archive.ics.uci.edu/dataset/186/wine+quality
ionosphere.csv: https://archive.ics.uci.edu/dataset/52/ionosphere


If you want to verify your results in two dimensions, the python code *plot_2D.py* have two functions can be usefull.

Just change the number of epochs, neurons, learning_rate and enjoy!