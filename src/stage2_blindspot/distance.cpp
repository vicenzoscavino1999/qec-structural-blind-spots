#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <vector>
using U = uint64_t;
using Bits = std::array<U,5>;
constexpr int D=320, M=2304, MAX=16;
static int nd, ne, best, wanted, predicted;
static std::vector<int> incident[D], heads, links;
static Bits cols[M], near_d[D];
static int labels[M], result[MAX], path[MAX];
static bool outside[M], blocked[M];
static U hashes[M], salt[D], calls, budget;
static bool cut;
static Bits add(const Bits &a,const Bits &b) {
    Bits c; for(int i=0;i<5;i++) c[i]=a[i]^b[i]; return c;
}
static int first(const Bits &a) {
    for(int j=0;j<5;j++) if(a[j]) return 64*j+std::countr_zero(a[j]);
    return -1;
}
static U hashbits(const Bits &s) {
    U h=0;
    for(int j=0;j<5;j++) for(U w=s[j];w;w&=w-1) h^=salt[64*j+std::countr_zero(w)];
    return h;
}
static unsigned bucket(U h) { return unsigned(h)&(heads.size()-1); }
static void init(int n,int m,const U *columns,const int *obs,const U *salts,const int *order) {
    nd=n; ne=m;
    for(int d=0;d<D;d++){ incident[d].clear(); near_d[d]={}; salt[d]=salts[d]; }
    int size=1;
    while(size<m*(m-1)/2) size*=2;
    heads.assign(size,-1);
    // Pair code = triangular row start plus the lower index; decoding via saved upper endpoint.
    links.assign(m*(m-1)/2,-1);
    for(int i=0;i<m;i++) {
        std::copy_n(columns+5*i,5,cols[i].begin());
        labels[i]=obs[i]; hashes[i]=hashbits(cols[i]);
        for(int j=0;j<i;j++) {
            int code=i*(i-1)/2+j;
            unsigned b=bucket(hashes[i]^hashes[j]);
            links[code]=heads[b]; heads[b]=code;
        }
    }
    for(int k=0;k<m;k++) {
        int e=order[k];
        for(int d=0;d<n;d++) if(cols[e][d/64] & (U(1)<<(d%64))) {
            incident[d].push_back(e);
            for(int j=0;j<5;j++) near_d[d][j]|=cols[e][j];
        }
    }
}
static std::vector<int> upper;
static void build_upper() {
    upper.resize(ne*(ne-1)/2);
    for(int e=1;e<ne;e++) std::fill_n(upper.begin()+e*(e-1)/2,e,e);
}
static void accept(int depth,int label,bool ext) {
    if(depth>=best || (wanted==1 && label==predicted) || (wanted==2 && !ext) ||
        (wanted==3 && label!=predicted)) return;
    best=depth; std::copy_n(path,depth,result);
}
static void dfs(const Bits &s,U h,int depth,int label,bool ext) {
    if(cut) return;
    if(budget && calls>=budget){cut=true;return;}
    calls++;
    int pivot=first(s), left=best-1-depth;
    if(pivot<0){accept(depth,label,ext);return;}
    if(left<=0) return;
    if(left<=2) {
        for(int e:incident[pivot]) if(!blocked[e] && cols[e]==s) {
            path[depth]=e; accept(depth+1,label^labels[e],ext||outside[e]); break;
        }
        if(best<=depth+2 || left<2) return;
        for(int code=heads[bucket(h)];code>=0;code=links[code]) {
            int a=upper[code], b=code-a*(a-1)/2;
            if(blocked[a]||blocked[b]|| (hashes[a]^hashes[b])!=h || add(cols[a],cols[b])!=s) continue;
            path[depth]=a;path[depth+1]=b;
            accept(depth+2,label^labels[a]^labels[b],ext||outside[a]||outside[b]);
            if(best==depth+2) break;
        }
        return;
    }
    Bits rem=s;
    int slots=left;
    for(int d=pivot;d>=0;d=first(rem)) {
        if(slots--==0) return;
        for(int j=0;j<5;j++) rem[j]&=~near_d[d][j];
    }
    // Children partition by the first selected incident edge in this fixed order.
    std::array<int,M> newly; int count=0;
    for(int e:incident[pivot]) {
        if(blocked[e]) continue;
        blocked[e]=true; newly[count++]=e; path[depth]=e;
        dfs(add(s,cols[e]),h^hashes[e],depth+1,label^labels[e],ext||outside[e]);
        if(cut||best<=depth+1) break;
    }
    for(int i=0;i<count;i++) blocked[newly[i]]=false;
}
static int solve(const U *syndrome,int cap,int mode,int pred,const unsigned char *inside,
                                            int exclude,U limit,int *sol,U *stats) {
    Bits s;std::copy_n(syndrome,5,s.begin());
    std::fill_n(blocked,ne,false);if(exclude>=0) blocked[exclude]=true;
    for(int e=0;e<ne;e++) outside[e]=!inside[e];
    wanted=mode;predicted=pred;calls=0;budget=limit;cut=false;best=cap+1;
    dfs(s,hashbits(s),0,0,false);
    stats[0]=calls;stats[1]=cut;
    if(best>cap) return -1;
    std::copy_n(result,best,sol);return best;
}

#include <iostream>
#include <random>
// Input is generated from the reconstructed Stim DEM and contains only integer indices.
int main() {
    int n,m,cap,count;
    if (!(std::cin>>n>>m>>cap>>count) || n<1 || n>D || m<1 || m>M || cap<1 || cap>=MAX) return 2;
    std::vector<U> columns(5*m);
    std::vector<int> obs(m),order(m);
    for (int e=0; e<m; ++e) {
        order[e]=e;
        int degree;
        if (!(std::cin>>obs[e]>>degree) || degree<1 || degree>n) return 3;
        for (int j=0; j<degree; ++j) {
            int v;
            if (!(std::cin>>v) || v<0 || v>=n) return 3;
            columns[5*e+v/64] |= U(1)<<(v%64);
        }
    }
    std::mt19937_64 rng(173001);
    std::array<U,D> salts{};
    for (auto& x:salts) x=rng();
    init(n,m,columns.data(),obs.data(),salts.data(),order.data());
    build_upper();
    std::vector<unsigned char> inside(m);
    int witness[MAX];
    U stats[2];
    for (int i=0; i<count; ++i) {
        int e;
        if (!(std::cin>>e) || e<0 || e>=m) return 4;
        int size=solve(&columns[5*e],cap-1,1,obs[e],inside.data(),e,0,witness,stats);
        if (stats[1]) return 5;
        std::cout << e << " " << stats[0] << " " << size;
        for (int j=0; j<size; ++j) std::cout << " " << witness[j];
        std::cout << "\n";
    }
}
