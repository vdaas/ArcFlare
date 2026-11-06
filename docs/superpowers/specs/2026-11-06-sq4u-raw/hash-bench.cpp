#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <chrono>
int main(){ size_t n=64u<<20; std::vector<uint8_t> v(n,7); uint64_t h=1;
 for(int r=0;r<5;r++){auto t=std::chrono::steady_clock::now();
 for(size_t i=0;i+8<=n;i+=8){uint64_t x;memcpy(&x,&v[i],8);h^=x;h*=0xFF51AFD7ED558CCDull;h^=h>>32;}
 printf("%.1f ms (h=%llx)\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count(),(unsigned long long)h);} }
