// Author: Dr. M Faisal Siddiqui
#include "basic_conv.h"
#include <cstdio>
#include <vector>
#include <cstdlib>
int main(int argc,char**argv){
  // argv1: weights f64 raw (61470), argv2: t10k images, argv3: labels, argv4: shift (4 => p>>4)
  int sh=atoi(argv[4]); std::vector<double> w(61470);
  FILE*f=fopen(argv[1],"rb"); fread(w.data(),8,61470,f); fclose(f);
  static data_t W[61470]; for(int i=0;i<61470;i++) W[i]=w[i];
  std::vector<unsigned char> im(16+10000*784), lb(8+10000);
  f=fopen(argv[2],"rb"); fread(im.data(),1,im.size(),f); fclose(f);
  f=fopen(argv[3],"rb"); fread(lb.data(),1,lb.size(),f); fclose(f);
  int n=argc>5?atoi(argv[5]):10000, ok=0;
  for(int s=0;s<n;s++){ static pix_t in[32][32];
    for(int y=0;y<32;y++)for(int x=0;x<32;x++){int yy=y-2,xx=x-2; int p=(yy>=0&&yy<28&&xx>=0&&xx<28)?im[16+s*784+yy*28+xx]:0; in[y][x]=p>>sh;}
    int c=top_function(in,W,W+150,W+2550,W+50550,W+60630); ok+=(c==lb[8+s]); }
  printf("fixed-point accuracy: %d/%d = %.2f%%\n",ok,n,100.0*ok/n); }
