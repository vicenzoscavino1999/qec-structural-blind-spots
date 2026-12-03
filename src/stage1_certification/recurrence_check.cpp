// Exercise the production Q32.96 kernels on a patch with conflicting and compatible pieces.
#include "b2_recurrencia_vectorial.cpp"
#include <iostream>

int main() {
    constexpr int n=8, count=4, lanes=3;
    Mask adjacent[n]{}, supports[count]{3, 12, 48, 192};
    for (int i=1; i<n; ++i) {
        adjacent[i-1] |= Mask(1)<<i;
        adjacent[i] |= Mask(1)<<(i-1);
    }
    initialize(n,adjacent,0,0);
    constexpr int stride=4*lanes+1;
    Fixed weights[count][stride]{}, result[stride]{};
    Word stats[4]{};
    for (int e=0; e<count; ++e) {
        Fixed q{0,Word(e+1)<<26};  // (e+1)/64 exactly
        for (int l=0; l<lanes; ++l) weights[e][4*l + (e+l)%4]=q;
        weights[e][4*lanes]=q;
    }
    if (spatial_partition_lanes(n,count,supports,lanes,&weights[0][0],result,stats)) return 2;
    for (int l=0; l<lanes; ++l) {
        Fixed single[count][5]{}, reference[5]{};
        for (int e=0; e<count; ++e) {
            std::copy_n(&weights[e][4*l],4,single[e]);
            single[e][4]=weights[e][4*lanes];
        }
        if (spatial_partition(n,count,supports,&single[0][0],reference,stats)) return 3;
        for (int c=0; c<5; ++c) {
            auto x=result[c==4 ? 4*lanes : 4*l+c];
            if (x.hi!=reference[c].hi || x.lo!=reference[c].lo) return 4;
            std::cout << x.hi << " " << x.lo << "\n";
        }
    }
}
