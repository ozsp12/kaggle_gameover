CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3

.PHONY: all clean
all: search exact tangent.so

search: search.cpp pack.hpp population.hpp lattice.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

exact: exact.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

tangent.so: tangent.cpp pack.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@

clean:
	rm -f search exact tangent.so
