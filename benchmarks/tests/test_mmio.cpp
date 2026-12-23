// A MatrixMarket entry must name a row and column inside the declared size.
#include "mmio.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

std::string write_matrix(const std::string& entry) {
    const std::string path = "mmio_index_bounds.mtx";
    std::ofstream(path) << "%%MatrixMarket matrix coordinate real general\n2 2 1\n" << entry << '\n';
    return path;
}

template <class Load>
bool rejects(Load load, const std::string& entry) {
    const std::string path = write_matrix(entry);
    try {
        load(path);
    } catch (const std::runtime_error& error) {
        return error.what() == "Entry outside the matrix in " + path;
    }
    return false;
}

} // namespace

int main() {
    int failures = 0;
    for (const char* entry : {"0 1 -1", "1 0 -1", "3 1 -1", "1 3 -1", "-1 1 -1"}) {
        if (!rejects(load_mtx_as_adjacency, entry)) ++failures, std::printf("adjacency accepted: %s\n", entry);
        if (!rejects(load_mtx_as_operator, entry)) ++failures, std::printf("operator accepted: %s\n", entry);
    }
    if (load_mtx_as_adjacency(write_matrix("1 2 -3")).adj[0].at(0).w != 3.0) ++failures;
    if (load_mtx_as_operator(write_matrix("2 1 -3")).A.coeff(1, 0) != -3.0) ++failures;
    std::remove("mmio_index_bounds.mtx");
    return failures;
}
