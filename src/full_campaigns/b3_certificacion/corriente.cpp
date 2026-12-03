#define G4_WIDE_GRAPH
#include "g4_crecimiento_grafo.cpp"
#include <chrono>

struct Seed {Mask on, off; bool interior, at_end, closed;};
struct Edge {Mask support; unsigned q; int unary;};
static Mask D, endsites, unknown, eligible;
static std::vector<Seed> seeds;
static std::vector<Edge> edges;
static std::unordered_map<Mask,unsigned> parity_cache;
EXPORT void config_collar(const Mask* ns, Mask all, Mask area, Mask end, Mask good,
                          const Mask* motifs, int n) {
    initialize(96,ns,{},{}); D=area;endsites=end;unknown=all&~D;eligible=good;
    seeds.clear();edges.clear();parity_cache.clear();
    for(int i=0;i<n;i++){
        Mask on=motifs[i];if(!on)continue;
        Mask off=neighbors(on)&~on;
        seeds.push_back({on,off,false,false,false});
    }
}
EXPORT void label_seeds(Mask physical_ends) {
    for(auto& z:seeds){z.interior=!(z.on&physical_ends);z.at_end=bool(z.on&endsites);z.closed=!((z.off|z.on)&unknown);}
}
EXPORT void add_edge(Mask m,unsigned q,int b){edges.push_back({m&D,q,b});}
static Mask flood(Mask r,Mask twice,Mask once){
    Mask f=r;
    while(f){Mask z=neighbors(f&twice)|(neighbors(f)&twice)|(neighbors(f&once)&once);f=z&~r;r|=f;}
    return r;
}
// Mask of admissible output currents at the observed end, 3 if a path to the unknown exterior remains.
static unsigned current(Mask s,Mask twice,Mask once){
    Mask r=flood(endsites,twice,once);
    if(r&unknown)return 3;
    return 1u<<(ones(r&s)%2);
}
// Bits 0-1 are attainable boundary currents for all accepted histories. Bits 2-3 are the case-2
// reference currents. Bit 4 is a necessary local condition for a mixed final case-2 island.
static unsigned analyze(Mask s) {
    Mask odd{},inside{},pinned{},required{};
    unsigned g=0;bool ambiguous=false,forced_interior=false;
    for(const auto& z:seeds){
        if((z.on&D&~s)||(z.off&s))continue;
        odd|=z.on;
        if(z.interior){inside|=z.on;forced_interior|=z.closed;}
        if(z.closed)required|=z.on;
        if(z.at_end){if(z.closed)g^=1;else ambiguous=true;}
        if(!z.interior && z.closed)pinned|=z.on;
    }
    for(Mask r=s;r;){
        Mask v=physical_component(r);r&=~v;
        if(!(neighbors(v)&unknown) && (ones(v)&1) && !(v&required))return 0;
    }
    Mask poss=s|unknown;
    Mask active=flood(inside,odd,poss);
    if(pinned) active&=~flood(pinned,required,s);
    Mask twice=odd|(poss&active&eligible),once=poss|active;
    unsigned main=current(s,twice,once);
    if(forced_interior)return main;
    // Retain every possible boundary seed (a site may occur in an alternative interior seed as well).
    Mask boundary_odd{};
    for(const auto& z:seeds)
        if(!z.interior && !(z.on&D&~s) && !(z.off&s))boundary_odd|=z.on;
    unsigned mix=current(s,boundary_odd,poss)==3;
    return main | ((ambiguous?3:1u<<g)<<2) | (mix<<4);
}
static unsigned get(Mask s){
    auto it=parity_cache.find(s);
    if(it!=parity_cache.end())return it->second;
    auto val=analyze(s);
    if(parity_cache.size()<1100000)parity_cache.emplace(s,val);
    return val;
}
EXPORT unsigned query_collar(Mask s,int tau) {
    unsigned a=get(s&D), wrong=1u<<(tau^1);
    return unsigned(bool(a&wrong)) | (unsigned(bool((a>>2)&wrong))<<1) | ((a>>4)<<2);
}
static std::vector<Mask> full_masks;static Mask rim;
EXPORT void current_reset(){full_masks.clear();rim=neighbors(unknown)&D;}
EXPORT void current_edge(Mask x){full_masks.push_back(x);}
// Residual = physical history XOR the reference correction inside initial lit components.
static bool reaches(Mask s,Mask un,const int* selected,int k){
    int tau=ones(un)%2;
    if((query_collar(s,tau)&3)!=3)return false;
    Mask open=s&rim;
    for(int j=0;j<k;j++){Mask e=full_masks[selected[j]];if(e&unknown)open|=e&D;}
    Mask change=open;
    while(change){
        Mask old=open;open|=neighbors(open&s)&s;
        for(int j=0;j<k;j++){Mask e=full_masks[selected[j]];if(e&open)open|=e&D;}
        change=open&~old;
    }
    if(!(open&endsites))return false;
    Mask charges=un,uncertain{};
    for(auto& z:seeds)if(z.at_end && !(z.on&D&~s) && !(z.off&s)){
        Mask anc=z.on&endsites;anc=anc&-anc;
        if(z.closed)charges=charges^anc;else uncertain|=anc;
    }
    return bool(open&uncertain)||(ones(open&charges)&1);
}
EXPORT void current_masses(int k,Word* out){
    out[0]=out[1]=0;int ix[5]{};
    auto walk=[&](auto&& rec,int start,int d,Mask s,Mask un,Word w)->void{
        if(d==k){out[reaches(s,un,ix,k)]+=w;return;}
        for(int i=start;i+(k-d)<=(int)edges.size();i++){
            ix[d]=i;const auto&e=edges[i];rec(rec,i+1,d+1,s^e.support,un|(e.unary?e.support:Mask{}),w*e.q);
        }
    };
    walk(walk,0,0,0,0,1);
}
EXPORT int test_history(int k,const int* ids){
    Mask s{},un{};
    for(int j=0;j<k;j++){const auto& e=edges[ids[j]];s=s^e.support;if(e.unary)un|=e.support;}
    return reaches(s,un,ids,k);
}
