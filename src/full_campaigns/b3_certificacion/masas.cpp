// Positive, integer enumeration of the parity pattern on a closed neighbourhood.
#define G4_WIDE_GRAPH
#include "g4_mascara.hpp"
#include <intrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <string>
using U=uint64_t;
constexpr int N=96, Ground=96, E=403, Max=7;
struct Num {
    U lo=0, hi=0;
    Num operator*(U b) const {
        U carry; U low=_umul128(lo,b,&carry);
        return {low,hi*b+carry};
    }
    Num operator*(Num b) const {
        Num v=(*this)*b.lo;v.hi+=lo*b.hi;return v;
    }
    Num& operator+=(Num a) {
        U before=lo;lo+=a.lo;hi+=a.hi+(lo<before);return *this;
    }
};
struct Edge {int a,b;U q;};
struct Group {int a,b;Mask col;U one=0,two=0,three=0;};
struct Census {int size;Mask s;int paths;double ratio;};
static Mask bit(int v){return Mask(1)<<v;}
static Edge physical[E];
static Mask near[N];
static int max_weight=6;
static bool reverse_order=false;
static bool wide_free=false;

struct Counter {
    std::vector<Group> group;
    int index[N+1][N+1];
    std::vector<int> incident[N];
    std::array<U,4> free={1,0,0,0};
    Num fourth{}, fifth{};
    U total_two=0;
    bool forbidden[E]={};
    int selected[Max+1]{};
    Num local[Max+1]{};
    Mask guarded{};
    std::vector<std::array<int,3>> triangles;
    bool have_triangles=false;
    Counter(Mask s) {
        guarded=s;
        for(Mask m=s;m;m&=m-1)guarded|=near[first_bit(m)];
        for(auto& row:index)std::fill(std::begin(row),std::end(row),-1);
        for(auto e:physical){
            bool aa=bool(guarded&bit(e.a)),bb=e.b!=Ground && bool(guarded&bit(e.b));
            if(!aa && !bb){
                if(wide_free){fifth+=fourth*e.q;fourth+=Num{free[3],0}*e.q;}
                for(int k=3;k>0;k--)free[k]+=e.q*free[k-1];continue;
            }
            int a=aa?e.a:e.b,b=aa&&bb?e.b:Ground;
            if(a>b)std::swap(a,b);
            int& i=index[a][b];
            if(i<0){
                i=(int)group.size();index[b][a]=i;
                group.push_back({a,b,bit(a)|(b==Ground?Mask{}:bit(b))});
                incident[a].push_back(i);if(b!=Ground)incident[b].push_back(i);
            }
            auto& g=group[i];g.three+=e.q*g.two;g.two+=e.q*g.one;g.one+=e.q;
        }
        for(const auto& g:group)total_two+=g.two;
        if(reverse_order)for(auto& v:incident)std::reverse(v.begin(),v.end());
    }
    void add_cycles(int depth,Num prod){
        if(!have_triangles){
            for(int i=0;i<(int)group.size();i++){
                auto [a,b,col,one,two,three]=group[i];
                for(int c=b+1;c<=Ground;c++)if(index[a][c]>=0 && index[b][c]>=0)
                    triangles.push_back({i,index[a][c],index[b][c]});
            }
            have_triangles=true;
        }
        for(auto ids:triangles)if(!forbidden[ids[0]] && !forbidden[ids[1]] && !forbidden[ids[2]])
            local[depth+3]+=prod*group[ids[0]].one*group[ids[1]].one*group[ids[2]].one;
    }
    void finish(int depth,Num prod) {
        int slack=max_weight-depth;
        if(slack>=4)std::abort();  // Higher even orders would require additional terms.
        local[depth]+=prod;
        if(slack>=2){
            U even=total_two;
            for(int j=0;j<depth;j++)even-=group[selected[j]].two;
            local[depth+2]+=prod*even;
            for(int j=0;j<depth;j++)if(group[selected[j]].three){
                Num v{group[selected[j]].three,0};
                for(int k=0;k<depth;k++)if(k!=j)v=v*group[selected[k]].one;
                local[depth+2]+=v;
            }
        }
        if(slack==3)add_cycles(depth,prod);
    }
    void visit(Mask remaining,int depth,Num prod){
        if(!remaining){finish(depth,prod);return;}
        int slack=2*(max_weight-depth)-ones(remaining);
        if(slack<0)return;
        int isolated=0,pivot=-1,best=N;
        for(Mask m=remaining;m;m&=m-1){
            int v=first_bit(m),adjacent=ones(remaining&near[v]);
            isolated+=(adjacent==0);
            if(isolated>slack)return;
            if(adjacent<best || (reverse_order && adjacent==best)){best=adjacent;pivot=v;}
        }
        int blocked[N+1],nb=0;
        for(int i:incident[pivot]){
            if(forbidden[i])continue;
            const auto& g=group[i];
            int other=g.a==pivot?g.b:g.a;
            int cost=other==Ground?1:(bool(remaining&bit(other))?0:2);
            if(cost>slack)continue;
            forbidden[i]=true;blocked[nb++]=i;
            selected[depth]=i;visit(remaining^g.col,depth+1,prod*g.one);
        }
        for(int j=0;j<nb;j++)forbidden[blocked[j]]=false;
    }
    Num weighted(int k,int least)const{
        Num value;
        for(int h=least;h<=k;h++){
            if(k-h>=4){if(local[h].lo || local[h].hi)std::abort();continue;}
            value+=local[h]*free[k-h];
        }
        return value;
    }
    Num with_background(int k)const{
        Num v;
        for(int h=3;h<=std::min(k,max_weight);h++){
            int d=k-h;
            Num outside=d==5?fifth:(d==4?fourth:Num{free[d],0});
            v+=local[h]*outside;
        }
        return v;
    }
};

struct EntryBin {U lo,hi;uint32_t paths,kind;};
static_assert(sizeof(EntryBin)==24);
static int aggregate(const char* file,std::ofstream& out,int from,int count){
    wide_free=true;reverse_order=false;
    std::ifstream list(file,std::ios::binary);
    list.seekg((std::streampos)from*sizeof(EntryBin));EntryBin a{};
    Num one[11][9]{},paths[11][9]{};
    U tallies[11]{},pairs[11]{};
    int done=0;
    for(;done<count && list.read((char*)&a,sizeof(a));done++){
        if(a.kind<6 || a.kind>10 || a.paths<1)return 8;
        Counter ctx({a.lo,a.hi});ctx.visit({a.lo,a.hi},0,{1,0});
        tallies[a.kind]++;pairs[a.kind]+=a.paths;
        for(int k=6;k<=8;k++){
            Num x=ctx.with_background(k);
            one[a.kind][k]+=x;paths[a.kind][k]+=x*a.paths;
        }
    }
    for(int kind=6;kind<=10;kind++)for(int k=6;k<=8;k++)
        out<<kind<<" "<<k<<" "<<tallies[kind]<<" "<<pairs[kind]<<" "
           <<one[kind][k].lo<<" "<<one[kind][k].hi<<" "
           <<paths[kind][k].lo<<" "<<paths[kind][k].hi<<"\n";
    return done==count && out?0:9;
}

int main(int argc,char** argv){
    if(argc<6)return 1;
    std::ifstream data(argv[1]);
    std::ofstream out(argv[3]);
    max_weight=std::stoi(argv[4]);
    int want=std::stoi(argv[5]);
    if(max_weight<4 || max_weight>Max)return 2;
    int limit=argc>=7?std::stoi(argv[6]):0;
    reverse_order=argc>=8;
    int dummy;
    for(int i=0;i<N;i++)data>>dummy;
    for(auto& e:physical){
        double odds;data>>e.a>>e.b>>e.q>>odds;
        if(e.b<0)e.b=Ground;
        else {near[e.a]|=bit(e.b);near[e.b]|=bit(e.a);}
    }
    if(!data || !out)return 3;
    if(want==0 && argc==8)return aggregate(argv[2],out,limit,std::stoi(argv[7]));
    std::ifstream list(argv[2]); if(!list)return 3;
    Census a;int completed=0;
    auto start=std::chrono::steady_clock::now();
    while(list>>a.size>>a.s.lo>>a.s.hi>>a.paths>>a.ratio){
        if(a.size!=want)continue;
        Counter ctx(a.s);
        ctx.visit(a.s,0,{1,0});
        out<<a.s.lo<<" "<<a.s.hi;
        for(int w=0;w<=max_weight;w++){
            auto v=ctx.weighted(w,0),u=ctx.weighted(w,5);
            out<<" "<<v.lo<<" "<<v.hi<<" "<<u.lo<<" "<<u.hi;
        }
        out<<"\n";
        if(++completed==limit)break;
    }
    std::cerr<<"supports "<<completed<<" seconds "<<std::chrono::duration<double>(
        std::chrono::steady_clock::now()-start).count()<<"\n";
    return out && completed?0:4;
}
