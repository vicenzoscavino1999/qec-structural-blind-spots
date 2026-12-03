#pragma once
#include <bit>
#include <cstdint>
#include <functional>

using Word=std::uint64_t;
#ifdef G4_WIDE_GRAPH
struct Mask {
    Word lo,hi;
    constexpr Mask(Word a=0,Word b=0):lo(a),hi(b) {}
    constexpr explicit operator bool() const { return lo || hi; }
    constexpr explicit operator int() const { return static_cast<int>(lo); }
    constexpr bool operator==(const Mask&) const = default;
    constexpr bool operator<(Mask b) const {return hi<b.hi || (hi==b.hi && lo<b.lo);}
    constexpr Mask operator&(Mask b) const {return {lo&b.lo,hi&b.hi};}
    constexpr Mask operator|(Mask b) const {return {lo|b.lo,hi|b.hi};}
    constexpr Mask operator^(Mask b) const {return {lo^b.lo,hi^b.hi};}
    constexpr Mask operator~() const {return {~lo,~hi};}
    constexpr Mask operator-(Mask b) const {return {lo-b.lo,hi-b.hi-(lo<b.lo)};}
    constexpr Mask operator-() const {return Mask{}-*this;}
    constexpr Mask operator<<(unsigned n) const {
        if(n==0) return *this;
        if(n>=64) return {0,lo<<(n-64)};
        return {lo<<n,(hi<<n)|(lo>>(64-n))};
    }
    Mask& operator|=(Mask b) {lo|=b.lo;hi|=b.hi;return *this;}
    Mask& operator&=(Mask b) {lo&=b.lo;hi&=b.hi;return *this;}
};
template<> struct std::hash<Mask> {
    std::size_t operator()(Mask s) const noexcept {
        // The remaining sites often have dozens of zero low bits after deletion.
        // Mix all bits before the hash table selects its bucket.
        Word v=s.lo^(s.hi*0x9e3779b97f4a7c15ULL);
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
        v=(v^(v>>27))*0x94d049bb133111ebULL;
        return static_cast<std::size_t>(v^(v>>31));
    }
};
constexpr int CAP=128;
inline int ones(Mask s) {return std::popcount(s.lo)+std::popcount(s.hi);}
inline int first_bit(Mask s) {return s.lo ? std::countr_zero(s.lo) : 64+std::countr_zero(s.hi);}
#else
using Mask=Word;
constexpr int CAP=64;
inline int ones(Mask s) {return std::popcount(s);}
inline int first_bit(Mask s) {return std::countr_zero(s);}
#endif
