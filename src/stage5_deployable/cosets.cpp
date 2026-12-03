// Positive log-odds on a binary syndrome/class space. Exact comparison of
// ambiguous paths uses the rational odds of the binary64 input priors.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>
using Word=uint32_t;
using Wide=uint64_t;
using Big=std::vector<Word>;
using Mask=std::array<Wide,3>;
static void multiply(Big& a,Wide f){
    Big b(a.size()+2,0);
    for(int j=0;j<2;j++){
        Wide part=Word(f>>(32*j)),carry=0;
        for(size_t i=0;i<a.size();i++){
            Wide q=Wide(a[i])*part+b[i+j]+carry;b[i+j]=Word(q);carry=q>>32;
        }
        b[a.size()+j]=Word(carry);
    }
    while(b.size()>1 && !b.back())b.pop_back();
    a.swap(b);
}
struct Path { Mask mask{}; Wide lo=0; int len=0; };
struct Optimizer {
    int n;const Word *cols;const Wide *weight,*numer,*denom;const int *group;
    std::vector<Wide> lower;std::vector<uint8_t> wt;
    std::unordered_map<Word,Path> memo;
    uint64_t checked=0, exact=0;
    Optimizer(int r,int nc,const Word*c,const Wide*w,const Wide*a,const Wide*b,const int*g):
        n(nc),cols(c),weight(w),numer(a),denom(b),group(g),lower(size_t(1)<<r,UINT64_MAX/4),wt(size_t(1)<<r,240){
        lower[0]=0;wt[0]=0;memo.emplace(0,Path{});
        for(int j=0;j<n;j++){
            Word col=c[j],half=std::bit_floor(col);if(!half)continue;
            for(Word base=0;base<lower.size();base+=2*half){
                for(Word i=base;i<base+half;i++){
                    Word k=i^col;Wide v=lower[i],z=lower[k];
                    lower[i]=std::min(v,z+w[j]);lower[k]=std::min(z,v+w[j]);
                    int vi=wt[i],vk=wt[k];
                    wt[i]=uint8_t(std::min(vi,vk+1));wt[k]=uint8_t(std::min(vk,vi+1));
                }
            }
        }
    }
    bool less(const Path& a,const Path& b){
        if(a.lo+a.len<=b.lo)return true;
        if(b.lo+b.len<=a.lo)return false;
        int counts[180]{}; Big l{1},r{1};
        for(int i=0;i<3;i++){
            Wide different=a.mask[i]^b.mask[i];
            while(different){
                int k=std::countr_zero(different);different&=different-1;
                counts[group[i*64+k]]+=((a.mask[i]>>k)&1)?1:-1;
            }
        }
        for(int k=0;k<n;k++)if(counts[k]){
            ++exact;
            for(int a=0;a<std::abs(counts[k]);a++){
                multiply(l,counts[k]>0?numer[k]:denom[k]);
                multiply(r,counts[k]>0?denom[k]:numer[k]);
            }
        }
        if(l.size()!=r.size())return l.size()<r.size();
        return std::lexicographical_compare(l.rbegin(),l.rend(),r.rbegin(),r.rend());
    }
    Path solve(Word s){
        auto it=memo.find(s);if(it!=memo.end())return it->second;
        Path best;bool got=false;
        for(int j=0;j<n;j++){
            Word prev=s^cols[j];
            if(lower[prev]+weight[j]>lower[s]+n)continue;
            Path a=solve(prev);Wide bit=Wide(1)<<(j%64);
            if(a.mask[j/64]&bit)continue;
            a.mask[j/64]|=bit;a.lo+=weight[j];a.len++;checked++;
            if(!got||less(a,best)){best=a;got=true;}
        }
        if(!got)throw 1;
        memo.emplace(s,best);return best;
    }
};
#if defined(_WIN32)
#define PUBLIC_SYMBOL __declspec(dllexport)
#else
#define PUBLIC_SYMBOL __attribute__((visibility("default")))
#endif
extern "C" PUBLIC_SYMBOL int cosets(int r,int n,const Word*c,const Wide*w,const Wide*num,const Wide*den,const int*groups,
             int m,const Word*target,Wide*out,uint8_t*hamming,Wide*count){
    try{
        Optimizer opt(r,n,c,w,num,den,groups);
        for(int i=0;i<m;i++){
            Word s=target[i];if(opt.wt[s]>=240)return 2;
            auto path=opt.solve(s);Word check=0;
            for(int j=0;j<n;j++)if((path.mask[j/64]>>(j%64))&1)check^=c[j];
            if(check!=s)return 3;
            for(int k=0;k<3;k++)out[3*i+k]=path.mask[k];
            hamming[i]=opt.wt[s];Word residual=s;
            while(residual){
                bool found=false;
                for(int j=0;j<n;j++)if(opt.wt[residual^c[j]]+1==opt.wt[residual]){
                    residual^=c[j];found=true;break;
                }
                if(!found)return 4;
            }
        }
        count[0]=opt.memo.size();count[1]=opt.checked;count[2]=opt.exact;
        return 0;
    }catch(...){return 5;}
}
