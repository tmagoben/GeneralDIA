// Optional acceleration for the two front-depth estimates in animate.py.
// C-order arrays. Distances along each ray are in depth steps.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void trace(int nu,int nv,int na,int nr,int nc,int nd,const float *mass,
                      const double *m,const double *p,const double *inv,
                      float high,float low, float *out) {
    struct Range {int start,end;};
    std::vector<Range> limits(nr*nc,Range{nd,0});
    // A trilinear crossing can only occur in cells incident to a vertex above
    // threshold. Bound their projected support along each ray, padded for
    // the two bracketing samples required for interpolation.
    double delta[3] = {};
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)delta[i]+=std::abs(inv[i*3+j]);
    for(int i=0;i<nu;++i)for(int j=0;j<nv;++j)for(int k=0;k<na;++k){
        if(mass[(i*nv+j)*na+k]<low) continue;
        int left[3],right[3];
        for(int x=0;x<3;++x){
            double center=inv[3*x]*(i-p[0])+inv[3*x+1]*(j-p[1])+inv[3*x+2]*(k-p[2]);
            left[x]=std::max(0,(int)std::floor(center-delta[x])-1);
            right[x]=(int)std::ceil(center+delta[x])+2;
        }
        for(int r=left[0];r<std::min(nr,right[0]);++r)
            for(int c=left[1];c<std::min(nc,right[1]);++c){
                Range& range=limits[r*nc+c];
                range.start=std::min(range.start,left[2]);
                range.end=std::max(range.end,std::min(nd,right[2]));
            }
    }
    for(int r=0;r<nr;++r)for(int c=0;c<nc;++c){
        int index=r*nc+c;
        const Range& range=limits[index];
        if(range.start>=range.end)continue;
        double o[3];
        for(int x=0;x<3;++x)o[x]=p[x]+r*m[x*3]+c*m[x*3+1];
        float last=0.f;
        for(int d=range.start;d<range.end;++d){
            double u=o[0]+m[2]*d,v=o[1]+m[5]*d,a=o[2]+m[8]*d;
            if(u<0||u>=nu-1||v<0||v>=nv-1||a<0||a>=na-1){last=0;continue;}
            int i=(int)u,j=(int)v,k=(int)a;
            double b=u-i,e=v-j,f=a-k;
            auto sample=[&](int off){
                auto q=mass+((i+off)*nv+j)*na+k;
                double one=q[0]*(1-f)+q[1]*f;
                double two=q[na]*(1-f)+q[na+1]*f;
                return one*(1-e)+two*e;
            };
            float s=(float)(sample(0)*(1-b)+sample(1)*b);
            if(s>=low && out[index]<0)out[index]=d-(s-low)/std::max(1e-22f,s-last);
            if(s>=high){out[index+nr*nc]=d-(s-high)/std::max(1e-22f,s-last);break;}
            last=s;
        }
    }
}
