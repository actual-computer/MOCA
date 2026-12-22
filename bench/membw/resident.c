// resident fraction of a file in the page cache (mincore). usage: resident <file>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
int main(int c, char **v) {
  int fd = open(v[1], O_RDONLY); struct stat st; fstat(fd, &st);
  void *m = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  size_t pg = 16384, n = (st.st_size + pg - 1) / pg, r = 0; char *vec = malloc(n);
  mincore(m, st.st_size, vec); for (size_t i = 0; i < n; i++) r += vec[i] & 1;
  printf("%s: %.1f%% resident (%.1f of %.1f GB)\n", v[1], 100.0 * r / n, r * pg / 1e9, st.st_size / 1e9);
}
