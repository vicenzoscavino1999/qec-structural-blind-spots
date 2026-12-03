// Enumerate all 6/7/8-vertex supports containing a shortest path between boundaries.
#define G4_WIDE_GRAPH
#include "g4_crecimiento_grafo.cpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <cmath>

constexpr int N=96, E=403;
static int layer[N],link_id[N][N],unary[N];
static double odds[E], max_screened=0, min_retained=1e300;
static int max_terms=0,max_factors=0;
static Mask marked_side{};
struct Candidate {int paths=0; double ratio=0.;};
static std::map<Mask,Candidate> candidates;
static std::map<Mask,int> six;
static std::unordered_map<Mask,int> seven,eight;
struct Option {unsigned change,logical; double mass;};

static void extend(std::array<int,6>& path,int depth){
    if(depth<6){
        for(int v=0;v<N;v++)if(layer[v]==depth && (!depth || link_id[path[depth-1]][v]>=0)){
            path[depth]=v;
            extend(path,depth+1);
        }
        return;
    }
    Mask p{};
    for(int v:path)p|=Mask(1)<<v;
    six[p]++;
    Mask ring=neighbors(p)&~p;
    for(Mask r=ring;r;r&=r-1)seven[p|(Mask(1)<<first_bit(r))]++;
    // For fixed endpoint class and required syndrome the solution of the chain is unique.
    double chain[2][64]{};
    for(int l=0;l<2;l++)for(int target=0;target<64;target++){
        double mass=l?odds[unary[path[0]]]:1.;
        int last=l;
        for(int j=0;j<6;j++){
            last^=(target>>j)&1;
            if(last)mass*=odds[j<5?link_id[path[j]][path[j+1]]:unary[path[5]]];
        }
        chain[l][target]=mass;
    }
    std::vector<Option> opts[N][2];
    int degree[N]{};
    for(int v=0;v<N;v++)if(!(p&(Mask(1)<<v))){
        std::vector<std::pair<int,int>> edges;
        for(int j=0;j<6;j++)if(link_id[v][path[j]]>=0)edges.push_back({link_id[v][path[j]],j});
        if(unary[v]>=0)edges.push_back({unary[v],-1});
        degree[v]=(int)edges.size();
        for(unsigned mask=0;mask<(1u<<edges.size());mask++){
            double mass=1.;unsigned change=0,logical=0;
            for(unsigned j=0;j<edges.size();j++)if(mask&(1u<<j)){
                mass*=odds[edges[j].first];
                if(edges[j].second>=0)change|=1u<<edges[j].second;
                else logical=bool(marked_side&(Mask(1)<<v));
            }
            opts[v][std::popcount(mask)%2].push_back({change,logical,mass});
        }
    }
    for(int x=0;x<N;x++)if(!(p&(Mask(1)<<x)))for(int y=x+1;y<N;y++)if(!(p&(Mask(1)<<y))){
        bool ax=bool(ring&(Mask(1)<<x)),ay=bool(ring&(Mask(1)<<y));
        int link=link_id[x][y];
        if(!((ax&&ay)||((ax||ay)&&link>=0)))continue;
        double z[2]{};int terms=0;
        for(int h=0;h<=int(link>=0);h++){
            for(const auto& a:opts[x][1^h])for(const auto& b:opts[y][1^h]){
                unsigned syn=63^a.change^b.change,l=a.logical^b.logical;
                double mass=a.mass*b.mass*(h?odds[link]:1.);
                z[0]+=mass*chain[l][syn];
                z[1]+=mass*chain[1^l][syn];
                terms++;
            }
        }
        if(z[0]<=0 || z[1]<=0)std::abort();
        max_terms=std::max(max_terms,terms);
        max_factors=std::max(max_factors,7+degree[x]+degree[y]+int(link>=0));
        Mask s=p|(Mask(1)<<x)|(Mask(1)<<y);
        eight[s]++;
        double r=z[1]/z[0];
        if(r<900.)max_screened=std::max(max_screened,r);
        else{
            min_retained=std::min(min_retained,r);
            auto& c=candidates[s];
            if(c.paths && std::abs(c.ratio/r-1)>1e-11)std::abort();
            c.paths++;c.ratio=r;
        }
    }
}
int main(int argc,char** argv){
    if(argc!=2)return 1;
    std::ifstream in(argv[1]);
    for(auto& row:link_id)std::fill(std::begin(row),std::end(row),-1);
    std::fill(std::begin(unary),std::end(unary),-1);
    for(auto& l:layer)in>>l;
    Mask near[N]{},boundary_mask{};
    for(int e=0;e<E;e++){
        int a,b,q;in>>a>>b>>q>>odds[e];
        if(b<0){
            unary[a]=e;boundary_mask|=Mask(1)<<a;
            if(layer[a]==0)marked_side|=Mask(1)<<a;
        }else{
            link_id[a][b]=link_id[b][a]=e;
            near[a]|=Mask(1)<<b;near[b]|=Mask(1)<<a;
        }
    }
    if(!in)return 2;
    initialize(N,near,boundary_mask,marked_side);
    std::array<int,6> path{};extend(path,0);
    std::ofstream cases("casos.tsv"),full("soportes.bin",std::ios::binary);
    cases<<std::setprecision(17);
    for(auto& [s,c]:candidates)cases<<8<<" "<<s.lo<<" "<<s.hi<<" "<<c.paths<<" "<<c.ratio<<"\n";
    for(auto& [s,n]:six)cases<<6<<" "<<s.lo<<" "<<s.hi<<" "<<n<<" 0\n";
    auto save=[&](Mask s,uint32_t paths,uint32_t kind){
        full.write((char*)&s.lo,8);full.write((char*)&s.hi,8);
        full.write((char*)&paths,4);full.write((char*)&kind,4);
    };
    for(auto& [s,n]:six)save(s,n,6);
    for(auto& [s,n]:seven)save(s,n,7);
    for(auto& [s,n]:eight){
        auto i=candidates.find(s);
        if(i!=candidates.end() && i->second.paths!=n)std::abort();
        save(s,n,i==candidates.end()?8:(i->second.ratio<999.?9:10));
    }
    std::cout<<std::setprecision(17)<<max_terms<<" "<<max_factors<<" "<<max_screened<<" "<<min_retained<<"\n";
    return full && cases ? 0 : 3;
}
