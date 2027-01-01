// Spanloom | public MIT interface. Coordinates are in pixels, not normalized UV.
// One output row per maximal, singly covered interval of a query segment.
// Gaps (-1) and conflicting chart overlaps (-2) are rows too.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#define SPAN_API extern "C" __declspec(dllexport)
#else
#define SPAN_API extern "C" __attribute__((visibility("default")))
#endif
namespace {
using std::abs;
using V3 = std::array<double, 3>;
constexpr double eps = 1e-11;
constexpr int bin = 8;

struct Face {
    int id;
    double x0, y0, sx, sy, tx, ty;
    V3 coordinates(double x, double y) const {
        double s = sx * (x-x0) + sy * (y-y0);
        double t = tx * (x-x0) + ty * (y-y0);
        return {1.0-s-t,s,t};
    }
};

struct Interval { double lo, hi; int id; std::uint64_t side; };
struct Row { double segment, face, start, stop; };
static_assert(sizeof(Row)==4*sizeof(double),"array must be packed");

struct Grid {
    int rows, cols, gx, gy;
    std::vector<Face> faces;
    std::vector<std::vector<int>> cells;
    std::vector<int> seen;
    int visit = 0;
    std::array<int,3> ids(int f) const {
        int a=f/2+f/2/(cols-1);
        if(f & 1) return {a+1,a+cols,a+cols+1};
        return {a,a+cols,a+1};
    }
    static int coord(double v, int n) {
        return int(std::max(0.0,std::min(v/bin,double(n-1))));
    }
    Grid(int r,int c,int w,int h,const double *uv,const unsigned char *mask):
        rows(r),cols(c),gx((w+bin-1)/bin),gy((h+bin-1)/bin),cells(gx*gy) {
        const int nf=2*(r-1)*(c-1);
        faces.reserve(nf);
        std::uint64_t refs=0;
        for(int f=0;f<nf;++f){
            if(!(mask[f/2] & (1<<(f&1))))continue;
            auto v=ids(f);
            auto a=uv+2*v[0], b=uv+2*v[1], d=uv+2*v[2];
            double x=b[0]-a[0],y=b[1]-a[1],s=d[0]-a[0],t=d[1]-a[1];
            double det=x*t-y*s;
            if(!std::isfinite(det)||abs(det)<1e-10)continue;
            int idx=int(faces.size());
            faces.push_back({f,a[0],a[1],t/det,-s/det,-y/det,x/det});
            int x0=coord(std::min({a[0],b[0],d[0]}),gx);
            int x1=coord(std::max({a[0],b[0],d[0]}),gx);
            int y0=coord(std::min({a[1],b[1],d[1]}),gy);
            int y1=coord(std::max({a[1],b[1],d[1]}),gy);
            refs+=std::uint64_t(x1-x0+1)*(y1-y0+1);
            if(refs>50000000)throw std::invalid_argument("excessive index");
            for(int j=y0;j<=y1;++j)for(int i=x0;i<=x1;++i)cells[j*gx+i].push_back(idx);
        }
        seen.resize(faces.size());
    }
    // Clip the line by all three barycentric half-spaces. Only a shared
    // topological edge can be counted twice without marking an overlap.
    void run(int n,const double *q,std::vector<Row> &out) {
        std::vector<double> cuts;
        std::vector<Interval> hits;
        for(int z=0;z<n;++z,q+=4) {
            if(++visit==std::numeric_limits<int>::max()){
                std::fill(seen.begin(),seen.end(),0);visit=1;
            }
            cuts.clear();hits.clear();cuts.push_back(0);cuts.push_back(1);
            int x0=coord(std::min(q[0],q[2]),gx),x1=coord(std::max(q[0],q[2]),gx);
            int y0=coord(std::min(q[1],q[3]),gy),y1=coord(std::max(q[1],q[3]),gy);
            for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x)for(int j:cells[y*gx+x]){
                if(seen[j]==visit)continue;
                seen[j]=visit;
                const auto &f=faces[j];
                auto a=f.coordinates(q[0],q[1]),b=f.coordinates(q[2],q[3]);
                double l=0,r=1;
                std::uint64_t side=0;
                for(int k=0;k<3;++k){
                    if(abs(a[k])<eps)a[k]=0;
                    if(abs(b[k])<eps)b[k]=0;
                    if(a[k]<0 && b[k]<0){l=2;break;}
                    if(a[k]<0)l=std::max(l,a[k]/(a[k]-b[k]));
                    if(b[k]<0)r=std::min(r,a[k]/(a[k]-b[k]));
                    if(a[k]==0 && b[k]==0){
                        auto v=ids(f.id);
                        int s=v[(k+1)%3],t=v[(k+2)%3];
                        side=(std::uint64_t(std::min(s,t)+1)<<32) | std::uint64_t(std::max(s,t)+1);
                    }
                }
                if(r-l<=eps)continue;
                hits.push_back({l,r,f.id,side});
                cuts.push_back(l);cuts.push_back(r);
            }
            if(hits.size()>8192)throw std::length_error("query crosses too many triangles");
            std::sort(cuts.begin(),cuts.end());
            double l=0;
            for(double r:cuts){
                if(r<=l+eps)continue;
                if(r>=1-eps)r=1;
                double m=(l+r)*0.5;
                int id=-1;
                std::uint64_t side=0;
                for(const auto &hit:hits){
                    if(m<hit.lo||m>hit.hi)continue;
                    if(id==-1){id=hit.id;side=hit.side;}
                    else if(side!=0 && hit.side==side)id=std::min(id,hit.id);
                    else{id=-2;break;}
                }
                if(!out.empty()&&out.back().segment==z && out.back().face==id)out.back().stop=r;
                else out.push_back({double(z),double(id),l,r});
                if(out.size()>12000000)throw std::length_error("too many intervals");
                l=r;
            }
        }
    }
};
} // namespace

SPAN_API int span_abi(){return 1;}
SPAN_API void *span_grid(int r,int c,int w,int h,const double *uv,const unsigned char *mask){
    if(!uv||!mask||r<2||c<2||r>4096||c>4096||w<1||h<1||w>16384||h>16384)return nullptr;
    try{return new Grid(r,c,w,h,uv,mask);}catch(...){return nullptr;}
}
SPAN_API void span_free(void *p){delete static_cast<Grid*>(p);}
SPAN_API int span_query(void *p,int n,const double *q,double *dst,int capacity){
    if(!p||!q||!dst||n<1||n>1000000||capacity<1)return -1;
    try{
        std::vector<Row> rows;rows.reserve(std::size_t(n)*2);
        static_cast<Grid*>(p)->run(n,q,rows);
        if(int(rows.size())<=capacity){
            for(auto &r:rows){
                *dst++=r.segment;*dst++=r.face;*dst++=r.start;*dst++=r.stop;
            }
        }
        return int(rows.size());
    }catch(...){return -1;}
}
