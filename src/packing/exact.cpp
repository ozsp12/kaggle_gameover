// Cross-check the serialized coordinates. Long double for score, integer
// predicates after rounding vertices to a grid of step 1e-11 for separation.
#include<bits/stdc++.h>
using namespace std;
using I=long long;
using E=__int128;
using F=long double;
constexpr F scale=1e11L;
struct P{I x,y;};
E area(P a,P b,P c){return E(b.x-a.x)*(c.y-a.y)-E(b.y-a.y)*(c.x-a.x);}
int sign(E x){return (x>0)-(x<0);}
bool intervals(I a,I b,I c,I d){return max(min(a,b),min(c,d))<=min(max(a,b),max(c,d));}
bool intersect(P a,P b,P c,P d){
 if(!intervals(a.x,b.x,c.x,d.x)||!intervals(a.y,b.y,c.y,d.y))return false;
 return sign(area(a,b,c))*sign(area(a,b,d))<=0&&sign(area(c,d,a))*sign(area(c,d,b))<=0;
}
struct Polygon{
 P q[16];I x0=LLONG_MAX,x1=LLONG_MIN,y0=LLONG_MAX,y1=LLONG_MIN;
 bool inside(P r)const{
 int num=0;
 for(int i=0;i<15;i++){
   P a=q[i],b=q[i+1];
   if(a.y<=r.y&&b.y>r.y&&area(a,b,r)>0)num++;
   if(a.y>r.y&&b.y<=r.y&&area(a,b,r)<0)num--;
 }
 return num;
 }
 bool conflict(const Polygon& other)const{
    if(x1<other.x0||x0>other.x1||y1<other.y0||y0>other.y1)return false;
    if(inside(other.q[0])||other.inside(q[0]))return true;
    for(int i=0;i<15;i++)for(int j=0;j<15;j++)if(intersect(q[i],q[i+1],other.q[j],other.q[j+1]))return true;
    return false;
 }
};
int main(int argc,char**argv){
 if (argc != 2) { cerr << "Usage: exact solution.csv\n"; return 2; }
 const int x[]={0,1250,625,2000,1000,3500,750,750,-750,-750,-3500,-1000,-2000,-625,-1250};
 const int y[]={8000,5000,5000,2500,2500,0,0,-2000,-2000,0,0,2500,2500,5000,5000};
 ifstream inp(argv[1]);
 string s;
 if (!getline(inp, s) || (s!="id,x,y,deg" && s!="id,x,y,deg\r")) return 2;
 F score=0;long long pairs=0,rows=0;
 for(int n=1;n<=200;n++){
    vector<Polygon> a(n);F x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
    for(int i=0;i<n;i++){
        if(!getline(inp,s))return 2;for(char&c:s)if(c==','||c=='s')c=' ';
        stringstream str(s);string id;F X,Y,A;if(!(str>>id>>X>>Y>>A) || !isfinite(A)) return 2;
        char b[32];snprintf(b,sizeof(b),"%03d_%d",n,i);if(id!=b||!(abs(X)<=100&&abs(Y)<=100))return 2;
        A=A*acosl(-1.L)/180;F cs=cosl(A)/10000,sn=sinl(A)/10000;
        auto &p=a[i];
        for(int k=0;k<15;k++){
           F fx=X+x[k]*cs-y[k]*sn,fy=Y+x[k]*sn+y[k]*cs;
           x0=min(x0,fx);x1=max(x1,fx);y0=min(y0,fy);y1=max(y1,fy);
           I px=llroundl(fx*scale),py=llroundl(fy*scale);p.q[k]={px,py};
           p.x0=min(px,p.x0);p.x1=max(px,p.x1);p.y0=min(py,p.y0);p.y1=max(py,p.y1);
        }
        p.q[15]=p.q[0];rows++;
        for(int j=0;j<i;j++){pairs++;if(p.conflict(a[j])){cerr<<"failed "<<n<<" "<<i<<" "<<j<<endl;return 1;}}
    }
    F L=max(x1-x0,y1-y0);score+=L*L/n;
 }
 if(getline(inp,s))return 2;
 cout<<setprecision(18)<<"verified "<<rows<<" rows / "<<pairs<<" pairs, sum "<<score<<endl;
}
