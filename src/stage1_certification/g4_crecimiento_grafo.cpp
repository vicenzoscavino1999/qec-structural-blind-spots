// Independent batch geometry for graphlike, degree-two clocks. Select mask width at build time.
#include <array>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <algorithm>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
#include "g4_mascara.hpp"
static Mask near_mask[CAP], table[CAP/8][256], boundary, marked;
static int bytes;
static int tick_limit=4;
struct Region { bool fallback, mixed, marked_only; };
static std::unordered_map<Mask, Region> cache;
struct Prediction { Mask standalone_region; int parity; };
static std::unordered_map<Mask,Prediction> known;
struct SingleGroup { Mask halo; Word odds; };
static std::vector<SingleGroup> single_groups;

EXPORT void initialize(int n, const Mask* neighbors, Mask single, Mask logical) {
    cache.clear();
    known.clear();
    single_groups.clear();
    bytes = (n+7)/8;
    tick_limit=4;
    boundary = single;
    marked = logical;
    for (int d=0; d<CAP; ++d) near_mask[d] = d<n ? neighbors[d] : Mask{};
    for (int j=0; j<bytes; ++j) {
        table[j][0] = 0;
        for (unsigned v=1; v<256; ++v)
            table[j][v] = table[j][v&(v-1)] | near_mask[8*j+std::countr_zero(v)];
    }
}
EXPORT void set_tick_limit(int limit) {tick_limit=limit;}
#ifdef G4_WIDE_GRAPH
EXPORT void initialize_words(int n,const Mask* neighbors,Word sl,Word sh,Word ml,Word mh) {
    initialize(n,neighbors,{sl,sh},{ml,mh});
}
#endif

static inline Mask neighbors(Mask x) {
    Mask result=0;
#ifdef G4_WIDE_GRAPH
    for (Word a=x.lo; a;) {
        int j=std::countr_zero(a)/8;
        Word shifted=a>>(8*j);
        result|=table[j][shifted&255];
        a &= ~(Word(255)<<(8*j));
    }
    for (Word b=x.hi; b;) {
        int j=std::countr_zero(b)/8;
        result|=table[8+j][(b>>(8*j))&255];
        b&=~(Word(255)<<(8*j));
    }
#else
    for (int j=0; x; ++j, x>>=8) result |= table[j][x&255];
#endif
    return result;
}
static Mask physical_component(Mask support) {
    Mask reached = support & -support, frontier = reached;
    while (frontier) {
        frontier = neighbors(frontier) & support & ~reached;
        reached |= frontier;
    }
    return reached;
}
static Region classify_region(Mask region) {
    auto it=cache.find(region);
    if (it!=cache.end()) return it->second;
    int twice_edges = 0;
    for (Mask r=region; r; r&=r-1)
        twice_edges += ones(near_mask[first_bit(r)] & region);
    const Mask singles = region & boundary;
    const int rank = ones(region) - (singles==0);
    const int nullity = twice_edges/2 + ones(singles) - rank;
    Region value{nullity>12, bool(singles & marked) && bool(singles & ~marked),
                 bool(singles) && !(singles & ~marked)};
    if (cache.size()<400000) cache.emplace(region,value);
    return value;
}

// 0/1 = accepted with determined parity, 2 = forced fallback/rejection,
// 3 = mixed-boundary MLC must be evaluated by the registered decoder.
// island_out optionally returns the actual final partition for an audit.
static int classify_batch(std::size_t n, const Mask* syndromes, const Mask* sources,
                    std::uint8_t* decisions, std::uint8_t* ticks, std::uint8_t* connected,
                    Mask* island_out, int stride,bool resolve_known,Word* partner_odds=nullptr) {
    for (std::size_t j=0; j<n; ++j) {
        const Mask lit=syndromes[j];
        Mask active=lit, once=0, twice=0;
        int tick=0, count=0;
        std::array<Mask,CAP> regions;
        while (active) {
            if (++tick>tick_limit) return -1;
            twice |= once & active;
            once |= active;
            active=0;
            count=0;
            for (Mask rest=lit; rest;) {
                Mask reached=rest & -rest, frontier=reached;
                while (frontier) {
                    // A pair is admitted when the two endpoint clocks sum to at least two.
                    Mask extra=neighbors(frontier & twice) | (neighbors(frontier & once) & once)
                               | (neighbors(frontier) & twice);
                    frontier=extra & ~reached;
                    reached |= frontier;
                }
                const Mask local=lit & reached;
                if ((ones(local)&1) && !(reached & twice & boundary)) active |= reached;
                regions[count++]=reached;
                rest &= ~reached;
            }
        }
        int bit=0;
        bool reject=false, mixed=false;
        Mask enlarged=sources[j];
        if (island_out && count>stride) return -2;
        for (int k=0; k<count; ++k) {
            const Mask r=regions[k];
            enlarged |= r;
            if (island_out) island_out[j*stride+k]=r;
            const Region info=classify_region(r);
            reject |= info.fallback;
            mixed |= info.mixed;
            if (info.marked_only) bit ^= ones(r & lit)&1;
        }
        decisions[j]=reject ? 2 : mixed ? 3 : bit;
        ticks[j]=static_cast<std::uint8_t>(tick);
        connected[j]=(physical_component(enlarged)==enlarged);
        if (resolve_known && connected[j] && reject) {
            auto shot=known.find(lit);
            if(shot!=known.end()) {
                decisions[j]=4+shot->second.parity;
            } else {
                int prediction=0;
                bool complete=true;
                for(int k=0;k<count && complete;++k) {
                    Mask r=regions[k];
                    if(!(r & marked)) continue; // No correction on this region can flip the observable.
                    Region info=classify_region(r);
                    if(!info.fallback && !info.mixed) {
                        prediction ^= ones(lit&r)&1;
                    } else {
                        auto local=known.find(lit&r);
                        if(local!=known.end() && local->second.standalone_region==r)
                            prediction ^= local->second.parity;
                        else complete=false;
                    }
                }
                if(complete) decisions[j]=4+prediction;
            }
        }
        if(partner_odds) {
            Word total=0;
            if(connected[j] && (decisions[j]<2 || decisions[j]>=4)) {
                for(const auto& group:single_groups)
                    if(!(enlarged & group.halo)) total+=group.odds;
            }
            partner_odds[j]=total;
        }
    }
    return 0;
}
EXPORT int classify(std::size_t n,const Mask* s,const Mask* u,std::uint8_t* p,std::uint8_t* t,
                    std::uint8_t* c,Mask* islands,int stride) {
    return classify_batch(n,s,u,p,t,c,islands,stride,false);
}
EXPORT void register_known(std::size_t n,const Mask* s,const Mask* standalone,const std::uint8_t* pred) {
    for(std::size_t i=0;i<n;++i) known[s[i]]={standalone[i],pred[i]};
}
EXPORT int classify_known(std::size_t n,const Mask* s,const Mask* u,std::uint8_t* p,
                          std::uint8_t* t,std::uint8_t* c) {
    return classify_batch(n,s,u,p,t,c,nullptr,0,true);
}
EXPORT void register_single_groups(int n,const Mask* halo,const Word* odds) {
    single_groups.clear();
    for(int i=0;i<n;++i) single_groups.push_back({halo[i],odds[i]});
}
EXPORT int classify_with_partners(std::size_t n,const Mask* s,const Mask* u,std::uint8_t* p,
                    std::uint8_t* t,std::uint8_t* c,Word* partner_odds) {
    return classify_batch(n,s,u,p,t,c,nullptr,0,true,partner_odds);
}

// Unsigned Q32.96. The checked partition functions stay below four.
struct Fixed { Word lo,hi; };
static Fixed plus(Fixed a,Fixed b) {
    Word lo=a.lo+b.lo;
    return {lo,a.hi+b.hi+(lo<a.lo)};
}
static Word mul64(Word a,Word b,Word& hi) {
#ifdef _MSC_VER
    return _umul128(a,b,&hi);
#else
    __uint128_t z=static_cast<__uint128_t>(a)*b; hi=z>>64; return z;
#endif
}
static Fixed product(Fixed a,Fixed b) {
    Word h0,h1,h2,h3;
    mul64(a.lo,b.lo,h0);
    Word m1=mul64(a.lo,b.hi,h1),m2=mul64(a.hi,b.lo,h2),m3=mul64(a.hi,b.hi,h3);
    Word t=h0+m1, mid=t+m2;
    Fixed high=plus(plus({m3,h3},{h1,0}),{h2,0});
    high=plus(high,{Word(t<h0)+Word(mid<t),0});
    return {(mid>>32)|(high.lo<<32),(high.lo>>32)|(high.hi<<32)};
}
static bool nonzero(Fixed v) {return v.lo || v.hi;}
static void add_product(Fixed& dest,Fixed a,Fixed b) {
    if (nonzero(a) && nonzero(b)) dest=plus(dest,product(a,b));
}
using Channels=std::array<Fixed,5>;
static void add_channels(Channels& v,const Fixed* w,const Channels& c) {
    for (int parity=0;parity<2;++parity) {
        if (nonzero(w[parity]))
            for (int t=0;t<4;++t) add_product(v[t^parity],w[parity],c[t]);
        if (nonzero(w[2+parity]))
            for (int t=0;t<2;++t) add_product(v[2+(t^parity)],w[2+parity],plus(c[t],c[2+t]));
    }
    if (nonzero(w[4]) && nonzero(c[4])) v[4]=plus(v[4],plus(product(w[4],c[4]),{1,0}));
}
EXPORT int evaluate_partition(int n,const int* empty,const std::int64_t* offsets,
                    const int* supports,const int* children,const Fixed* weights,Fixed* output) {
    std::vector<std::array<Fixed,5>> nodes(n);
    const Fixed one{0,Word(1)<<32};
    nodes[0][0]=nodes[0][4]=one;
    for (int i=1;i<n;++i) {
        auto v=nodes[empty[i]];
        for (auto j=offsets[i];j<offsets[i+1];++j) {
            auto w=weights+5*supports[j];
            const auto& c=nodes[children[j]];
            add_channels(v,w,c);
        }
        if (v[4].hi >= (Word(4)<<32)) return -1;
        nodes[i]=v;
    }
    for (int k=0;k<5;++k) output[k]=nodes.back()[k];
    return 0;
}

// Factor the available graph into independent pieces, then apply site deletion
// to a connected piece. Every support is connected and contains at least two
// vertices. Removing an isolated available vertex therefore preserves all weights.
namespace {
struct Candidate { Mask support,halo,head; int label; };
struct Group { Mask head; int begin,end; };
class SpatialPartition {
    std::array<std::vector<Candidate>,CAP> candidates;
    std::array<std::vector<Group>,CAP> groups;
    std::unordered_map<Mask,unsigned> memo;
    std::vector<Channels> values;
    const Fixed* weights;
public:
    Word terms=0, splits=0;
    bool overflow=false;
    SpatialPartition(int count,const Mask* supports,const Fixed* w):weights(w) {
        for (int i=0;i<count;++i) {
            Mask s=supports[i],tail=s&(s-1);
            Mask head=tail&-tail;
            tail &= tail-1;
            head |= tail&-tail;
            candidates[first_bit(s)].push_back({s,s|neighbors(s),head,i});
        }
        for (int site=0;site<CAP;++site) {
            auto& items=candidates[site];
            std::sort(items.begin(),items.end(),[](auto a,auto b){return a.head<b.head;});
            for(int i=0,j;i<int(items.size());i=j) {
                j=i+1;
                while(j<int(items.size()) && items[j].head==items[i].head) ++j;
                groups[site].push_back({items[i].head,i,j});
            }
        }
        Channels unit{}; unit[0]=unit[4]={0,Word(1)<<32};
        values.push_back(unit); memo.emplace(0,0);
    }
    unsigned solve(Mask mask) {
        mask &= neighbors(mask);
        auto cached=memo.find(mask);
        if (cached!=memo.end()) return cached->second;
        Mask connected=physical_component(mask);
        Channels v{};
        if (connected!=mask) {
            ++splits;
            unsigned a=solve(connected),b=solve(mask^connected);
            if(weights) add_channels(v,values[a].data(),values[b]);
        } else {
            unsigned empty=solve(mask&(mask-1));
            if(weights) v=values[empty];
            int site=first_bit(mask);
            for (const auto& g:groups[site]) {
                if ((g.head&mask)!=g.head) continue;
                for(int i=g.begin;i<g.end;++i) {
                    const auto& c=candidates[site][i];
                    if ((c.support&mask)!=c.support) continue;
                    unsigned child=solve(mask & ~c.halo);
                    if(weights) add_channels(v,weights+5*c.label,values[child]);
                    ++terms;
                }
            }
        }
        if(weights && v[4].hi >= (Word(4)<<32)) overflow=true;
        unsigned index=weights ? unsigned(values.size()) : 0;
        if(weights) values.push_back(v);
        memo.emplace(mask,index);
        return index;
    }
    Channels get(unsigned i) const {return values[i];}
    Word states() const {return memo.size();}
};
}
EXPORT int spatial_partition(int n,int count,const Mask* supports,const Fixed* weights,
                             Fixed* output,Word* stats) {
    SpatialPartition problem(count,supports,weights);
    unsigned root=problem.solve((Mask(1)<<n)-1);
    auto v=problem.get(root);
    std::copy(v.begin(),v.end(),output);
    stats[0]=problem.states(); stats[1]=problem.terms; stats[2]=problem.splits;
    return problem.overflow ? -1 : 0;
}
