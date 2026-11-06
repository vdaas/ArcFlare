#include "hdf5_io.hpp"
#include <cstdio>
int main(int argc,char**argv){int n=atoi(argv[2]);for(int i=0;i<n;i++){auto a=h5_read_float(argv[1],"test");auto b=h5_read_int(argv[1],"neighbors");auto c=h5_read_float(argv[1],"distances");
 if(a.n_rows!=10000||a.n_cols!=128||b.n_rows!=10000||b.n_cols!=100||c.n_rows!=10000||c.n_cols!=100){printf("BAD dims iter %d: %d %d %d %d %d %d\n",i,a.n_rows,a.n_cols,b.n_rows,b.n_cols,c.n_rows,c.n_cols);return 2;}}
 printf("ok %d iters\n",n);}
