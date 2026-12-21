// Machine Learning engine: data and preparation. Already solved in src/engine/,
// except the functions marked "given", which are in src/given.cpp.
//
// Everything is in the namespace ml.
#pragma once
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>
#include "ml/rng.hpp"

namespace ml {

using Vec = std::vector<double>;

// A table read from a CSV: the header names and the cells, as text
struct Table {
   std::vector<std::string>              columns;
   std::vector<std::vector<std::string>> rows;
};

// A dataset ready to learn from: row n is (X[n], y[n])
struct Dataset {
   std::vector<Vec> X;       // inputs, each one with x0 = 1 first
   std::vector<int> y;       // labels: the class, from 0 to K - 1
   std::vector<int> match;   // match each row comes from
};

// (given) Splits a line into cells by the separator
std::vector<std::string> split(std::string const& line, char sep);
// (given) Appends row i of "from" to "to"
void push_row(Dataset& to, Dataset const& from, std::size_t i);

// (engine) reads a CSV with a header and ';' as separator
Table read_csv(std::istream& in);
// (engine) position of the column "name" in the header, or -1 if it is not there
int column_index(Table const& t, std::string const& name);

// (engine) builds the Dataset of a recording: the inputs are the RAM bytes in
// "bytes" (columns ram0 to ram127) and the label is the position of the column
// "action" in "actions". Rows whose action is not in "actions" are skipped
Dataset make_dataset(Table const& t, std::vector<int> const& bytes,
                     std::vector<int> const& actions);

// (engine) splits by whole matches: a fraction "fraction" of the matches goes to
// the second dataset and the rest to the first one
std::pair<Dataset, Dataset> split_by_match(Dataset const& d, double fraction, Rng& rng);

// (engine) how many rows there are of each class, from 0 to k - 1
std::vector<int> class_counts(std::vector<int> const& y, int k);
// (engine) evens out the classes: each class keeps, at random, at most
// "max_ratio" times the rows of the smallest class that has rows
Dataset balance(Dataset const& d, int k, double max_ratio, Rng& rng);

// Mean and standard deviation of each input (input 0, x0 = 1, is left as it is)
struct Standardizer {
   Vec mean;
   Vec sd;
};
// (engine) computes the mean and the standard deviation of each input
Standardizer fit_standardizer(Dataset const& train);
// (engine) standardizes the inputs: (x - mean) / sd
void standardize(Standardizer const& s, Dataset& d);

} // namespace ml
