// Bloque 2, P1.1: la recurrencia espacial de G4 con varios carriles en una sola pasada.
//
// Incluye g4_crecimiento_grafo.cpp tal cual, sin modificarlo: el recorrido (neighbors, physical_component,
// candidatos y grupos), la aritmética Q32.96 (plus, product, add_product) y add_channels son los de G4.
// La DLL exporta además todas las funciones de G4, de modo que el núcleo viejo y el nuevo salen del mismo
// binario.
//
// Cada carril (una combinación de solver y regla) lleva sus cuatro canales conocidos: aceptado sin fallo,
// aceptado con fallo, rechazado sin fallo y rechazado con fallo. El canal 4, la masa total superior, no
// depende de las decisiones y se comparte. add_channels actualiza los canales 0 a 3 solo con los pesos y
// los hijos de esos canales, y el canal 4 solo con el canal 4; por eso cada carril reproduce exactamente
// la llamada de G4 con sus pesos. El driver comprueba que el canal 4 de los pesos es idéntico en todos
// los carriles antes de llamar.
//
// Disposición: pesos [count][4*lanes+1], resultado [4*lanes+1], valores por estado con el mismo paso.
#include "g4_crecimiento_grafo.cpp"
#include <memory>

namespace {
constexpr int MAX_LANES=64;
const Fixed ZERO{0,0};

// Un carril: los canales 0 a 3 con add_channels de G4 y el canal 4 a cero en los pesos, así que
// add_channels no lo toca. Después, el canal 4 compartido, una sola vez, también con add_channels.
static void add_lanes(Fixed* v,const Fixed* w,const Fixed* c,int lanes) {
    const int k=4*lanes;
    for (int L=0;L<lanes;++L) {
        const int o=4*L;
        Channels vv{v[o],v[o+1],v[o+2],v[o+3],ZERO};
        const Fixed ww[5]{w[o],w[o+1],w[o+2],w[o+3],ZERO};
        const Channels cc{c[o],c[o+1],c[o+2],c[o+3],c[k]};
        add_channels(vv,ww,cc);
        for (int t=0;t<4;++t) v[o+t]=vv[t];
    }
    Channels vv{ZERO,ZERO,ZERO,ZERO,v[k]};
    const Fixed ww[5]{ZERO,ZERO,ZERO,ZERO,w[k]};
    const Channels cc{ZERO,ZERO,ZERO,ZERO,c[k]};
    add_channels(vv,ww,cc);
    v[k]=vv[4];
}

class LanePartition {
    std::array<std::vector<Candidate>,CAP> candidates;
    std::array<std::vector<Group>,CAP> groups;
    std::unordered_map<Mask,unsigned> memo;
    static constexpr int SHIFT=14, BLOCK=1<<SHIFT;
    std::vector<std::unique_ptr<Fixed[]>> blocks;  // bloques fijos: los punteros a valores no se mueven
    std::vector<Fixed> scratch;                     // un acumulador por nivel de recursión
    unsigned used=0;
    const Fixed* weights;
    int lanes,stride;
    Fixed* slot(unsigned i) {return blocks[i>>SHIFT].get()+std::size_t(i&(BLOCK-1))*stride;}
    unsigned push(const Fixed* v) {
        if ((used&(BLOCK-1))==0) blocks.emplace_back(new Fixed[std::size_t(BLOCK)*stride]);
        std::copy(v,v+stride,slot(used));
        return used++;
    }
public:
    Word terms=0, splits=0;
    bool overflow=false;
    LanePartition(int count,const Mask* supports,const Fixed* w,int l)
        :scratch(std::size_t(CAP+2)*(4*l+1)),weights(w),lanes(l),stride(4*l+1) {
        // Mismos candidatos y grupos que SpatialPartition de G4.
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
        std::vector<Fixed> unit(stride,ZERO);
        const Fixed one{0,Word(1)<<32};
        for (int L=0;L<lanes;++L) unit[4*L]=one;
        unit[4*lanes]=one;
        push(unit.data()); memo.emplace(0,0);
    }
    // El mismo recorrido que SpatialPartition::solve. Cada llamada recursiva quita al menos un sitio,
    // así que la profundidad no pasa de CAP y basta un acumulador por nivel.
    unsigned solve(Mask mask,int depth) {
        mask &= neighbors(mask);
        auto cached=memo.find(mask);
        if (cached!=memo.end()) return cached->second;
        Mask connected=physical_component(mask);
        Fixed* v=scratch.data()+std::size_t(depth)*stride;
        if (connected!=mask) {
            ++splits;
            unsigned a=solve(connected,depth+1),b=solve(mask^connected,depth+1);
            std::fill(v,v+stride,ZERO);
            add_lanes(v,slot(a),slot(b),lanes);
        } else {
            unsigned empty=solve(mask&(mask-1),depth+1);
            std::copy(slot(empty),slot(empty)+stride,v);
            int site=first_bit(mask);
            for (const auto& g:groups[site]) {
                if ((g.head&mask)!=g.head) continue;
                for(int i=g.begin;i<g.end;++i) {
                    const auto& c=candidates[site][i];
                    if ((c.support&mask)!=c.support) continue;
                    unsigned child=solve(mask & ~c.halo,depth+1);
                    add_lanes(v,weights+std::size_t(stride)*c.label,slot(child),lanes);
                    ++terms;
                }
            }
        }
        if (v[4*lanes].hi >= (Word(4)<<32)) overflow=true;
        unsigned index=push(v);
        memo.emplace(mask,index);
        return index;
    }
    const Fixed* get(unsigned i) {return slot(i);}
    Word states() const {return memo.size();}
    Word value_bytes() const {return Word(blocks.size())*BLOCK*stride*sizeof(Fixed);}
};
}

// stats: estados, transiciones, factorizaciones y bytes reservados para los valores.
EXPORT int spatial_partition_lanes(int n,int count,const Mask* supports,int lanes,const Fixed* weights,
                                   Fixed* output,Word* stats) {
    if (lanes<1 || lanes>MAX_LANES || !weights) return -2;
    LanePartition problem(count,supports,weights,lanes);
    unsigned root=problem.solve((Mask(1)<<n)-1,0);
    const Fixed* v=problem.get(root);
    std::copy(v,v+4*lanes+1,output);
    stats[0]=problem.states(); stats[1]=problem.terms; stats[2]=problem.splits; stats[3]=problem.value_bytes();
    return problem.overflow ? -1 : 0;
}
