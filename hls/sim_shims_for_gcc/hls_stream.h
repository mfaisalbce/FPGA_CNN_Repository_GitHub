// Author: Dr. M Faisal Siddiqui
#pragma once
#include <deque>
namespace hls { template<class T> class stream { std::deque<T> q; public:
 stream(){} stream(const char*){} void write(const T&v){q.push_back(v);} T read(){T v=q.front();q.pop_front();return v;}
 void read(T&v){v=read();} bool empty(){return q.empty();} bool full(){return false;}
 stream& operator<<(const T&v){write(v);return *this;} stream& operator>>(T&v){v=read();return *this;} }; }
