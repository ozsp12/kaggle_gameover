// R5 packing search. All modes read and write rows of n, x, y, degrees
// separated by whitespace. Each snapshot covers all 200 sizes.
#include "lattice.hpp"

// Simulated annealing under compression for small n.
namespace little {
void shove(V &y,int pivot,double extent){
 int n=y.size()/3; int mode=rng()%12; P c=pos(y,pivot);
 double pitch[]={.412409,.38,.214,.28,.6};double angle=pitch[rng()%5];
 double sign=(u()<.5?-1:1);
 if(mode<2){
    for(int i=0;i<n;i++)if((pos(y,i)-c).norm2()<1.2)y[3*i+2]=(round(y[3*i+2]*alpha/(pi/2))*pi/2+sign*angle)/alpha;
 }else if(mode<4){
    int q=(pivot+1+rng()%(n-1))%n;
    swap(y[3*q+2],y[3*pivot+2]);if(u()<.29)y[3*q+2]+=pi/alpha;
 }else if(mode<7){
    double a=sign*(.1+.72*sq(u()));
    for(int i=0;i<n;i++){
       auto r=pos(y,i)-c;
       if(r.norm2()>sq(extent))continue;
       auto p=c+r.rot({cos(a),sin(a)});
       y[3*i]=p.x;y[3*i+1]=p.y;y[3*i+2]+=a/alpha;
    }
 }else if(mode<9){
    int k=3*pivot;double R=.5*y.back()-.31;
    y[k]=R*(u()-.5)*2;y[k+1]=R*(u()-.5)*2;
    if(u()<.72)y[k+rng()%2]=sign*R;
    y[k+2]=(angle*(u()<.5?-1:1)+(rng()%4)*pi/2)/alpha;
 }else if(mode==9){
    int k=3*pivot;
    y[k+2]=round(y[k+2]*alpha/(pi/2))*(pi/2)/alpha+angle*sign/alpha;
    for(int i=0;i<n;i++)if((pos(y,i)-c).norm2()<sq(extent)){
       y[i*3]+=(u()-.5)*.17;y[i*3+1]+=(u()-.5)*.17;y[i*3+2]+=(u()-.5)*.28;
    }
 }else if(mode==10){
    double a=sign*(pi/2)*(u()<.6?1:2);
    y[pivot*3+2]+=a/alpha;
 }else{
    double a=sign*(u()-.5)*.2;
    for(int i=0;i<n;i++){
       auto p=pos(y,i).rot({cos(a),sin(a)});
       y[3*i]=p.x;y[3*i+1]=p.y;y[3*i+2]+=a/alpha;
    }
 }
}
bool scan(int n,int steps){
 Problem p(n);p.eps=1.4e-7;LB lb(p.D);
 double L=e[n].loss(),d=.0009+.021*sq(u()),goal=L-d;p.force=-1;
 V x=e[n].pick(3.8);
 if(u()<.45){int r=n+(u()<.5?-1:1);x=e[r].pick(2.2);if(r>n)erase_edge(x,n);else add_edge(x,n);}
 if(u()<.25)x=random_grid(n,L);
 x.back()=goal;double f=lb.run(p,x,90),low=f;V best=x;
 double t0=.000011+.00042*sq(u());
 bool win=false;
 for(int it=0;it<steps;it++){
    if(it%11==10&&u()<.46){x=best;f=low;}
    V y=x;int j=pickedge(x);
    if(u()<.70){
        V c=costs(x);double tot=0;
        for(double&v:c){v=sqrt(v);tot+=v;}
        double r=tot*u();j=0;while(j<n-1&&r>c[j])r-=c[j++];
    }
    shove(y,j,.48+u()*.84);
    if(u()<.2)shove(y,pickedge(y),.7);
    double score=lb.run(p,y,54,1.e-18);
    double temp=t0*pow(.01,1.*it/steps);
    if(score<=f-temp*log(u())) {
       f=lb.run(p,y,57,1.e-18);x=y;
       if(f<low)low=f,best=x;
    }
    if(low<1.e-12)break;
 }
 if(low<.00037){
    p.eps=1.4e-7;
    V z=improve(p,best,.0045,410);
    if(e[n].push(z))win=true;
 }
 return win;
}
int run(int argc,char**argv){
 init();string out=argv[1];int sec=atoi(argv[2]);rng.seed(4836529513);
 load_inputs(argc, argv);
 cerr<<"start "<<report(out)<<endl;
 for(int it=0;;it++){
   int wins=0;
   for(int n=5;n<=41;n++){
      for(int j=0;j<max(1,42/n);j++)if(scan(n,100+rng()%172)){wins++;cerr<<" n "<<n<<" L "<<setprecision(12)<<e[n].loss()<<endl;}
      if(clock()/CLOCKS_PER_SEC>=sec){cerr<<"end "<<report(out)<<endl;return 0;}
   }
   if(it%3==0||wins)cerr<<"sweep "<<it<<" gain "<<wins<<" score "<<setprecision(12)<<report(out)<<" cpu "<<clock()*1./CLOCKS_PER_SEC<<endl;
 }
}
}  // namespace little

// Choose stressed neighbourhoods and rotate near the boundary.
namespace flank {
const double corner=.4124102;
inline double rt(double x){return remainder(x,pi*.5);}
double axis(double t,double jitter){
  double a[]={corner,-corner,.214,-.214,.303,-.303,.381,-.381,.614,-.614,0.0};double o=a[rng()%11];
  return t-rt(t-o)+(u()-.5)*jitter;
}
int choose(const V&c,double poww){
 double w[201],total=0;
 for(int i=0;i<c.size();i++)total+=w[i]=pow(c[i]+1.e-17,poww);
 double z=u()*total;int i=0;while(i+1<c.size()&&z>w[i])z-=w[i++];return i;
}
bool fixzone(V&x,int j,int trials){
 int n=x.size()/3;
 vector<pair<double,int>> near;
 double rad=.64+1.11*u(),stretch=.38+.76*u();
 double angle=(rng()%4)*pi/4;
 if(u()<.45)angle=x[3*j+2]*alpha;
 P w{cos(angle),sin(angle)};
 double maxd=0;
 for(int i=0;i<n;i++){
    P r=pos(x,i)-pos(x,j);double d2=sq(r.dot(w)*stretch)+sq(r.cross(w));
    near.push_back({d2,i});
 }
 sort(near.begin(),near.end());
 int m=min(n,3+(int)(15*u()));vector<int>sel;
 for(int i=0;i<m;i++){sel.push_back(near[i].second);maxd=max(maxd,sqrt((pos(x,sel.back())-pos(x,j)).norm2()));}
 for(int i=m;i<n;i++)if((pos(x,near[i].second)-pos(x,j)).norm2()<sq(maxd+1.35))sel.push_back(near[i].second);
 Zone z(m,x,sel);z.eps=1.e-7;LB lb(3*m);
 V raw(3*m),best,g(3*m);
 for(int i=0;i<m;i++)copy_n(x.begin()+3*sel[i],3,raw.begin()+3*i);
 double f=z.eval(raw,g),mx=f;
 if(f<1e-13)return false;
 auto wall=[&](P p){return max(abs(p.x),abs(p.y));};
 for(int t=0;t<trials;t++){
   V v=raw;
   int k=0;
   if(t>2&&u()<.55)k=rng()%m;
   double d=.04+.25*sq(u());int mode=rng()%9;double a=(u()<.5?-1:1)*(.06+.77*sq(u()));
   if(t==0){a=.21;mode=0;}if(t==1){a=-.21;mode=0;}
   if(mode==0||mode==1){
      v[3*k+2]+=a/alpha;
      v[3*k]+=(u()-.5)*d;v[3*k+1]+=(u()-.5)*d;
   }else if(mode==2){
      v[3*k+2]=axis(alpha*raw[3*k+2],.02)/alpha;
   }else if(mode<=5){
      P p=pos(raw,k);
      for(int i=0;i<m;i++){
        P y=pos(raw,i)-p;
        if(y.norm2()>sq(rad))continue;
        double q=exp(-y.norm2()/sq(rad*.77));double rot=a*q;
        if(mode==4)rot=a*(u()<.3?-1:1)*(.3+.7*q);
        if(mode==5&&wall(pos(raw,i))<x.back()*.5-.65)continue;
        v[3*i+2]+=rot/alpha;
        P y2=mode==3?y.rot({cos(rot),sin(rot)})-y:P{(u()-.5)*d,(u()-.5)*d};
        v[i*3]+=y2.x;v[i*3+1]+=y2.y;
      }
   }else if(mode==6){
      int h=rng()%m;swap(v[3*k+2],v[3*h+2]);if(u()<.4)v[3*k+2]+=pi/alpha;
   }else{
      for(int i=0;i<m;i++){
        if(u()<.43&&i!=k)continue;
        double a0=v[3*i+2]*alpha;
        v[3*i+2]=axis(a0,.055)/alpha;
        if(mode==7){v[3*i]+=(u()-.5)*.18;v[3*i+1]+=(u()-.5)*.18;}
      }
   }
   double val=lb.run(z,v,31,1.e-17);
   if(val<1.32*mx)val=lb.run(z,v,38,1.e-17);
   if(val<mx*.99986){
      bool ok=true;
      for(int i=0;i<m;i++)if((pos(v,i)-pos(raw,i)).norm2()>.108)ok=false;
      if(ok){mx=val;best=v;}
      if(mx<f*.48)break;
   }
 }
 if(best.empty())return false;
 for(int i=0;i<m;i++)copy_n(best.begin()+i*3,3,x.begin()+sel[i]*3);
 return true;
}
bool polish(int n,int steps,double scale){
 Problem p(n);p.force=-1;p.eps=1.1e-7;LB lb(p.D);
 V x=e[n].pool[0];x.back()-=scale;
 double f=lb.run(p,x,118),f0=f;int draws=0;
 for(int k=0;k<steps&&f>1.e-12;k++){
   V c=costs(x);
   int j=choose(c,.32+2.9*sq(u()));
   V y=x;
   if(fixzone(y,j,7+rng()%12)){
      double score=lb.run(p,y,70);if(score<f){f=score;x=y;}
   }
   if(k==steps/2&&f>.998*f0)break;
 }
 if(f>.9999*f0&&f>1.e-8)return false;
 p.eps=3.e-8;
 p.force=.002;p.L=x.back();lb.run(p,x,185);
 p.force=0;lb.run(p,x,470,2.e-17);
 if(p.mdep>=p.eps*.9)lb.run(p,x,470,2.e-17);
 return e[n].push(x);
}
int run(int argc,char**argv){
 init();rng.seed(132525108);string out=argv[1];double sec=atof(argv[2]);
 load_inputs(argc, argv);
 cerr<<"start "<<setprecision(13)<<report(out)<<endl;
 for(int it=0;;it++){
   vector<int>seq;for(int n=11;n<=200;n++)seq.push_back(n);shuffle(seq.begin(),seq.end(),rng);
   int done=0,wins=0;
   for(int n:seq){
      double a[]={.025,.011,.044,.006,.019};
      if(polish(n,14+220/n,a[it%5]*(.65+.65*u()))){wins++;cerr<<"win "<<n<<" "<<e[n].loss()<<endl;}
      if(++done%60==0||done==seq.size())cerr<<"pass "<<it<<" "<<done<<" "<<wins<<" "<<report(out)<<" CPU "<<clock()*1./CLOCKS_PER_SEC<<endl;
      if(clock()*1./CLOCKS_PER_SEC>=sec){cerr<<"end "<<report(out)<<endl;return 0;}
   }
 }
}
}  // namespace flank

// Remove or insert parallel strips using the lattice catalog.
namespace seam {
int run(int argc,char**argv){
 init();string out=argv[1];double sec=atof(argv[2]);rng.seed(1337280159);
 auto elapsed=[](){return clock()*1./CLOCKS_PER_SEC;};
 load_inputs(argc, argv);
 cerr<<"start "<<setprecision(14)<<report(out)<<endl;
 for(int pass=0;;pass++){
    int total=0,selected=0,wins=0;
    for(int n=0;n<=200;n++)bank[n].clear();
    for(int m=11;m<=200;m++){
      Cell q(e[m].pick(5.));
      for(int t=0;t<132;t++){
         int mode=t/2; V y=q.generate(mode,t%2);
         if(y.empty())continue;
         int n=y.size()/3;
         Problem p(n);p.force=-1;p.eps=1.e-7;V g(p.D);
         double f=p.eval(y,g);
         total++;
         if(f>.26)continue;
         auto &a=bank[n];
         a.push_back({f,m,move(y),mode%9});
         if(a.size()>75)trim(n,34);
      }
    }
    for(int n=5;n<=200;n++)trim(n,12);
    cerr<<"bank "<<pass<<" "<<total<<" cpu "<<elapsed()<<endl;
    vector<int> ns;for(int n=5;n<=200;n++)ns.push_back(n);shuffle(ns.begin(),ns.end(),rng);
    int done=0;
    for(int n:ns){
       Problem p(n);p.force=-1;p.eps=4.e-7;LB opt(p.D);
       auto& pool=bank[n];
       double target=e[n].loss()-.004-.011*sq(u());
       for(auto& o:pool){o.y.back()=target;o.score=opt.run(p,o.y,40);}
       trim(n,3);
       for(auto &o:pool){
          if(o.score>.0075)continue;
          selected++;
          V y=o.y;
          p.force=-1;
          double f=opt.run(p,y,100);
          if(f>.0035)continue;
          for(int j=0;j<5&&f>2.e-9;j++){
             V c=costs(y);int idx=max_element(c.begin(),c.end())-c.begin();V z=y;
             if(evolve(z,idx,14,.45+.55*u())){
                double g=opt.run(p,z,62);if(g<f)y=z,f=g;
             }
          }
          if(f>.0013)continue;
          double old=e[n].loss();
          V q=improve(p,y,.0045+.012*u(),250);
          if(e[n].push(q)){wins++;cerr<<"win "<<n<<" L "<<e[n].loss()<<" donor "<<o.source<<" mode "<<o.op<<" gain "<<(old*old-sq(e[n].loss()))/n<<endl;}
       }
       if(++done%50==0||done==ns.size())cerr<<"p "<<pass<<" count "<<done<<" selected "<<selected<<" wins "<<wins<<" score "<<report(out)<<" CPU "<<elapsed()<<endl;
       if(elapsed()>sec){cerr<<"end "<<report(out)<<endl;return 0;}
    }
 }
}
}  // namespace seam

// Cut and combine strips from different sizes.
namespace strips {
struct Cut {
 V tiles;
 int m,idx,num;
 double width,depth,pitch,frac,angle,period;
 int count()const{return tiles.size()/3;}
};
vector<Cut> catalog[2];
void discover(int m,const V&source,int pass){
 Cell c(source);
 for(int j=0;j<2;j++)for(int b=0;b<2;b++){
   V x=symmetry(c.x,2*b);
   double ang=0,den=0;
   for(int i=0;i<m;i++){
      double t=remainder(x[3*i+2]*alpha,pi);
      if(abs(t)<.50){ang+=t;den++;}
   }
   ang/=max(1.,den);
   double L=x.back();
   if(ang<0){x=symmetry(x,4);ang=-ang;}
   double width=c.a.x, pitch=c.b.y;
   int h=max(2,(int)round((L-.246)/pitch));
   double size=(L-.25)/h;
   double extra=.22,off=(u()<.6?.0:(u()-.5)*.16);
   int r=j?max(2,(int)round((L-extra)/width)):h;
   double cell=(L-extra)/r;
   for(int k=1;k<r;k++){
      double depth=cell*k+.5*extra;
      double posThreshold=depth-L/2;
      V a;
      for(int i=0;i<m;i++){
        P p=pos(x,i);
        double d=cos(x[3*i+2]*alpha);
        d=d>.6?1:d<-.6?-1:0;
        double proj=j?p.x+d*.132:p.y+.5*c.dy*d;
        if(j==1)proj+=off*p.y;
        if(proj<posThreshold) a.insert(a.end(),x.begin()+3*i,x.begin()+3*i+3);
      }
      if(a.size()<3||a.size()>=3*m)continue;
      catalog[j].push_back({move(a),m,b,k,L,depth,size,(double)k/r,ang,width});
   }
 }
}
V combine(const Cut&a,const Cut&b,int j,double L,bool mirror){
  V x;
  double H=a.depth+b.depth;
  double asym=1.+(u()-.5)*.2;
  for(int h=0;h<2;h++){
      auto &part=h?b:a;
      auto &z=part.tiles;
      double span=(L-.52)/(part.width-.52);
      double deep=(L-.50)/(H-.50);
      double shift=(L-part.width)*.5;
      for(int i=0;i<part.count();i++){
         double X=z[3*i],Y=z[3*i+1],t=z[3*i+2];
         if(j)swap(X,Y);
         X*=1+(span-1.)*asym;
         Y=(Y+.5*(part.width-H))*deep;
         if(h){X=-X;Y=-Y;t+=pi/alpha;if(mirror){X=-X;t=-t+(j?pi/alpha:0);}}
         if(j)swap(X,Y);
         x.insert(x.end(),{X,Y,t});
      }
  }
  x.push_back(L);return x;
}
void buildbank(int pass){
 int attempted=0,accepted=0,emitted=0;int j=(pass+0)%3==1;
 catalog[1].clear();catalog[0].clear();
 for(int m=9;m<=200;m++){
    discover(m,e[m].pool[0],pass);
    if(e[m].pool.size()>1&&u()<.7)discover(m,e[m].pool[1+rng()%(e[m].pool.size()-1)],pass);
 }
 vector<int> ord(catalog[j].size());iota(ord.begin(),ord.end(),0);shuffle(ord.begin(),ord.end(),rng);
 for(int ii:ord){
   Cut const&a=catalog[j][ii];
   for(int kk:ord){
     auto &b=catalog[j][kk];
     if(ii>kk&&u()<.96)continue;
     if(a.m==b.m&&a.idx!=b.idx)continue;
     if(abs(a.width-b.width)>(pass<2?.52:.95))continue;
     int n=a.count()+b.count();if(n<8||n>200)continue;
     double L=e[n].loss();double H=a.depth+b.depth;
     if(abs(H-L)>.37)continue;
     if(abs(a.width-L)>.58||abs(b.width-L)>.58)continue;
     if(j&&abs(a.pitch-b.pitch)>.154)continue;
     if(!j&&abs(a.period-b.period)>.122)continue;
     if(abs(a.angle-b.angle)>.32)continue;
     attempted++;
     bool reflect=pass%3==2&&u()<.64;
     V x=combine(a,b,j,L,reflect);
     Problem p(n);p.force=-1;p.eps=2.e-7;
     V g(p.D);
     double f=p.eval(x,g);
     if(f>.085||f<5.e-14)continue;
     accepted++;
     auto &v=bank[n];
     v.push_back({f,a.m*1000+b.m,move(x),j+2*int(reflect)});
     if(v.size()>=62)trim(n,28);
   }
 }
 for(int i=1;i<=200;i++){trim(i,15);emitted+=bank[i].size();}
 cerr<<" catalog generated "<<attempted<<" accepted "<<accepted<<" selected "<<emitted<<" cpu "<<clock()*1./CLOCKS_PER_SEC<<endl;
}
int run(int argc,char**argv){
 init();string out=argv[1];double sec=atof(argv[2]);rng.seed(1388151842);
 auto elapsed=[](){return clock()*1./CLOCKS_PER_SEC;};
 load_inputs(argc, argv);
 cerr<<"start "<<setprecision(14)<<report(out)<<endl;
 for(int pass=0;;pass++){
    int total=0,selected=0,wins=0;
    for(int n=0;n<=200;n++)bank[n].clear();
    buildbank(pass);
    vector<int> ns;for(int n=5;n<=200;n++)ns.push_back(n);shuffle(ns.begin(),ns.end(),rng);
    int done=0;
    for(int n:ns){
       Problem p(n);p.force=-1;p.eps=4.e-7;LB opt(p.D);
       auto& pool=bank[n];
       double target=e[n].loss()-.003-.024*sq(u());
       for(auto& o:pool){o.y.back()=target;o.score=opt.run(p,o.y,40);}
       trim(n,4);
       for(auto &o:pool){
          if(o.score>.0075)continue;
          selected++;
          V y=o.y;
          p.force=-1;
          double f=opt.run(p,y,100);
          if(f>.0035)continue;
          for(int j=0;j<5&&f>2.e-9;j++){
             V c=costs(y);int idx=max_element(c.begin(),c.end())-c.begin();V z=y;
             if(evolve(z,idx,14,.45+.55*u())){
                double g=opt.run(p,z,62);if(g<f)y=z,f=g;
             }
          }
          if(f>.0013)continue;
          double old=e[n].loss();
          V q=improve(p,y,.0045+.012*u(),250);
          if(e[n].push(q)){wins++;cerr<<"win "<<n<<" L "<<e[n].loss()<<" donor "<<o.source<<" mode "<<o.op<<" gain "<<(old*old-sq(e[n].loss()))/n<<endl;}
       }
       if(++done%50==0||done==ns.size())cerr<<"p "<<pass<<" count "<<done<<" selected "<<selected<<" wins "<<wins<<" score "<<report(out)<<" CPU "<<elapsed()<<endl;
       if(elapsed()>sec){cerr<<"end "<<report(out)<<endl;return 0;}
    }
 }
}
}  // namespace strips

// Change the pitch, shear and phase of a strip transfer.
namespace warp {
struct Fabric:Cell{
  using Cell::Cell;
  V generate(int jump,int grow,int variant){
    double LX=x.back(),LY=LX;
    if(!grow&&LX<jump*b.y+1.95)return {};
    if(grow&&LX+jump*b.y>8.57)return {};
    V out=x;
    double sign=grow?1.:-1.;
    int nx=max(1,int(round(jump*b.y/a.x)));
    if(u()<.22)nx=max(1,nx+(u()<.52?-1:1));
    vector<int> passes(nx,0);
    passes.insert(passes.end(),jump,1);
    if(variant%3==0)shuffle(passes.begin(),passes.end(),rng);
    else if(variant%3==1)reverse(passes.begin(),passes.end());
    double mirror=u()<.5?-1:1;
    for(int ix:passes){
      int n=out.size()/3;
      if(n>250||n<5)return {};
      V next;
      P t=ix?b:a;
      double pitch=ix?t.y:t.x;
      int mode=variant%5;
      if(mode<=1||u()<.32){if(ix)t.x=0;else t.y=0;}
      else if(mode==3&&u()<.45){if(ix)t.x*=.45;else t.y*=.4;}
      double len=ix?LY:LX;
      double q=u()-.5;
      double c=q*(len-pitch-.38);
      double th=(u()-.5)*.195;
      if(u()<.47)th=0.;
      double phase=(u()-.5)*.24,delta=.5*dy;
      if(mode==1){phase=0;delta=0;}
      if(mode==2){phase=.125;delta=.14;}
      if(mode==4)q*=1.06;
      if(ix&&mode!=1){
         int r=max(1,int(round((LY-.25)/b.y)));
         c=(round(c/b.y-.5*(r-1))+.5*(r-1))*b.y;
      }
      double jitter=u()<.17?.041:0.;
      for(int i=0;i<n;i++){
         P r=pos(out,i);double ori=out[3*i+2],d=cos(alpha*ori)>0?1:-1;
         double z=(ix?r.y+r.x*th+delta*d:r.x+r.y*th+phase*d);
         z+=(u()-.5)*jitter;
         auto emit=[&](P p){
           next.push_back(p.x);next.push_back(p.y);
           next.push_back(ori);
         };
         if(grow){
           if(z>=c-.5*pitch)emit(r+t*.5);
           if(z< c+.5*pitch)emit(r-t*.5);
         }else{
           if(z>=c+.5*pitch)emit(r-t*.5);
           if(z< c-.5*pitch)emit(r+t*.5);
         }
      }
      (ix?LY:LX)+=pitch*sign;
      next.push_back((LX+LY)*.5);out.swap(next);
    }
    int n=out.size()/3;
    if(n>200||n<6||n==x.size()/3)return {};
    double L=e[n].loss();
    double xmin=99,xmax=-99,ymin=99,ymax=-99;
    for(int i=0;i<n;i++){
       Tree t;t.set(out[3*i],out[3*i+1],out[3*i+2]*alpha);
       xmin=min(xmin,t.xmin);xmax=max(xmax,t.xmax);ymin=min(ymin,t.ymin);ymax=max(ymax,t.ymax);
    }
    if(max(ymax-ymin,xmax-xmin)>L+.61)return {};
    for(int i=0;i<n;i++){
       out[3*i]=(out[3*i]-.5*(xmin+xmax))*(L-.48)/(xmax-xmin-.48);
       out[3*i+1]=(out[3*i+1]-.5*(ymin+ymax))*(L-.48)/(ymax-ymin-.48);
    }
    out.back()=L-.004;
    return out;
  }
};
int run(int argc,char**argv){
 init();string out=argv[1];double sec=atof(argv[2]);rng.seed(2853736501);
 auto elapsed=[](){return clock()*1./CLOCKS_PER_SEC;};
 load_inputs(argc, argv);
 cerr<<"start "<<setprecision(14)<<report(out)<<endl;
 for(int pass=0;;pass++){
    int total=0,selected=0,wins=0;
    for(int n=0;n<=200;n++)bank[n].clear();
    for(int m=12;m<=200;m++){
      Fabric q(e[m].pick(4.));
      for(int t=0;t<244;t++){
         int mode=(int)(1+(t/2)%3); V y=q.generate(mode,t%2,t/6);
         if(y.empty())continue;
         int n=y.size()/3;
         Problem p(n);p.force=-1;p.eps=1.e-7;V g(p.D);
         double f=p.eval(y,g);
         total++;
         if(f>.10)continue;
         auto &a=bank[n];
         a.push_back({f,m,move(y),mode%9});
         if(a.size()>75)trim(n,34);
      }
    }
    for(int n=5;n<=200;n++)trim(n,14);
    cerr<<"bank "<<pass<<" "<<total<<" cpu "<<elapsed()<<endl;
    vector<int> ns;for(int n=5;n<=200;n++)ns.push_back(n);shuffle(ns.begin(),ns.end(),rng);
    int done=0;
    for(int n:ns){
       Problem p(n);p.force=-1;p.eps=4.e-7;LB opt(p.D);
       auto& pool=bank[n];
       double target=e[n].loss()-.002-.025*sq(u());
       for(auto& o:pool){o.y.back()=target;o.score=opt.run(p,o.y,40);}
       trim(n,3);
       for(auto &o:pool){
          if(o.score>.0075)continue;
          selected++;
          V y=o.y;
          p.force=-1;
          double f=opt.run(p,y,100);
          if(f>.0035)continue;
          for(int j=0;j<5&&f>2.e-9;j++){
             V c=costs(y);int idx=max_element(c.begin(),c.end())-c.begin();V z=y;
             if(evolve(z,idx,14,.45+.55*u())){
                double g=opt.run(p,z,62);if(g<f)y=z,f=g;
             }
          }
          if(f>.0015)continue;
          double old=e[n].loss();
          V q=improve(p,y,.0045+.012*u(),250);
          if(e[n].push(q)){wins++;cerr<<"win "<<n<<" L "<<e[n].loss()<<" donor "<<o.source<<" mode "<<o.op<<" gain "<<(old*old-sq(e[n].loss()))/n<<endl;}
       }
       if(++done%50==0||done==ns.size())cerr<<"p "<<pass<<" count "<<done<<" selected "<<selected<<" wins "<<wins<<" score "<<report(out)<<" CPU "<<elapsed()<<endl;
       if(elapsed()>sec){cerr<<"end "<<report(out)<<endl;return 0;}
    }
 }
}
}  // namespace warp

// Transfer a configuration to a nearby size by relocating a tree.
namespace relay {
int pressure_index(const V&x){
 int n=x.size()/3;
 auto c=costs(x);double s=0;
 double exponent=.4+2.8*sq(u());
 for(double &w:c){w=pow(w+1.e-17,exponent);s+=w;}
 double z=u()*s;int idx=0;while(idx<n-1&&z>c[idx])z-=c[idx++];
 return idx;
}
V relocate(const V&source, double target,Problem &p,LB &lb,int steps){
 int n=p.n;
 V x=source;
 int m=x.size()/3;
 if(n>m){
   double slack=target-x.back();
   int side=rng()%4;
   double f=u();
   for(int i=0;i<m;i++){
      for(int a=0;a<2;a++){
         double sc=x[3*i+a]/(x.back()-.49);
         if(a==side%2)sc=sc*(1-f)+f*(side<2?-.48:.48);
         x[3*i+a]+=sc*slack;
      }
   }
 }
 x.back()=target;
 P old;double oldangle=0;
 bool self=n==m;
 if(self){
    lb.run(p,x,106);
    int j=pressure_index(x);
    if(u()<.13)j=pickedge(x);
    old=pos(x,j);oldangle=x[3*j+2]*alpha;
    x.erase(x.begin()+3*j,x.begin()+3*j+3);
 }
 Problem sub(n-1);sub.force=-1;LB worker(sub.D);worker.run(sub,x,68);
 V base=x;base.insert(base.begin(),{0,0,0});
 vector<int> seq(n);iota(seq.begin(),seq.end(),0);Zone z(1,base,seq);z.eps=1.0e-7; LB unit(3);
 vector<pair<double,V>> proposals,chosen;
 V g(3);
 for(int j=0;j<1560;j++){
   int i=rng()%(n-1);P a=pos(x,i);
   double t=x[3*i+2]*alpha;
   V v(3);
   double r=(target-.47)*.5;
   if(j%7==0 || j%7==3){
      double width=r-u()*.26;int k=rng()%2;
      v[k]=width*(u()<.5?1:-1);v[1-k]=(2*u()-1)*r;
      double theta=atan2(v[1],v[0])-pi/2;
      if(u()<.45)theta=(rng()%4)*pi/2+(u()<.5?-1:1)*.4124;
      else theta+=2*pi*u();
      v[2]=theta/alpha;
   }else if(j%7==1){
      double angle=t+pi;double c=cos(t),s=sin(t);
      double h=u()<.5?.23:.32;
      double w=u()<.5?-.28:.28;
      v[0]=a.x+w*c-h*s+(u()-.5)*.18;v[1]=a.y+h*c+w*s+(u()-.5)*.18;v[2]=(angle+(u()-.5)*.34)/alpha;
   }else if(j%7==2){
      double angle=2*pi*u(),d=.34+.4*u();
      v[0]=a.x+d*cos(angle);v[1]=a.y+d*sin(angle);
      v[2]=(t+pi*(rng()%2)+(u()-.5)*.6)/alpha;
   }else if(j%7>=5){
      int q=rng()%(n-1);
      double ang=x[3*q+2]*alpha;
      bool flip=u()<.5;
      double dx=flip?-.303:.273;
      double dy=.285;
      if(u()<.26){dx=flip?-.38:.16;dy=.35;}
      if(u()<.25){dx=flip?-.283:.326;dy=.242;}
      double rt=remainder(ang,pi*.5);
      if(rt<0)dx=-dx;
      P pp=pos(x,q)+P{dx,dy}.rot({cos(ang-rt),sin(ang-rt)});
      v[0]=pp.x;v[1]=pp.y;v[2]=(ang+pi+(u()-.5)*.17)/alpha;
   }else{
      v[0]=(2*u()-1)*r;v[1]=(2*u()-1)*r;v[2]=2*pi*u()/alpha;
   }
   if(abs(v[0])>r||abs(v[1])>r)continue;
   if(self&&(pos(v,0)-old).norm2()<.027&&cos(v[2]*alpha-oldangle)>.75)continue;
   double cost=z.eval(v,g);proposals.emplace_back(cost,v);
 }
 int limit=min(65,(int)proposals.size());
 partial_sort(proposals.begin(),proposals.begin()+limit,proposals.end());
 for(int j=0;j<limit;j++){
    V y=proposals[j].second;
    double f=unit.run(z,y,29);
    bool skip=self&&(pos(y,0)-old).norm2()<.018&&cos(y[2]*alpha-oldangle)>.80;
    for(auto &q:chosen)if((pos(q.second,0)-pos(y,0)).norm2()<.012&&cos((y[2]-q.second[2])*alpha)>.88)skip=true;
    if(!skip)chosen.emplace_back(f,y);
 }
 sort(chosen.begin(),chosen.end());
 double best=1.e7;V result;
 for(int i=0;i<min(steps,(int)chosen.size());i++){
    V y=x;V &v=chosen[i].second;y.insert(y.end()-1,v.begin(),v.end());
    if(i%2||u()<.3){
       // Open a local cavity before bringing in the new tree.
       double stretch=.042+.13*u();
       for(int k=0;k<n-1;k++){
          P d=pos(y,k)-pos(y,n-1);double r=d.norm2();
          double gain=stretch*exp(-r*1.52)/(sqrt(r)+.05);
          y[k*3]+=d.x*gain;y[k*3+1]+=d.y*gain;
       }
    }
    double f=lb.run(p,y,66);
    if(f<best)best=f,result=y;
    if(best<1.e-10)break;
 }
 if(result.empty())return insert(p,lb,x,target,5);
 return result;
}
V repair(V y,Problem&p,LB &lb,int steps){
   int n=p.n; double f=lb.run(p,y,136);
   if(f>.0030)return {};
   V best=y;double low=f;
   for(int k=0;k<steps&&f>1.e-12;k++){
       int idx=pressure_index(y);
       if(k%3==0){V c=costs(y);idx=max_element(c.begin(),c.end())-c.begin();}
       V z=y;
       if(k%4==2){
         double t=.08+.24*u(),d=.04+.27*u();
         for(int i=0;i<n;i++)if((pos(z,i)-pos(y,idx)).norm2()<.91){
           z[3*i]+=(u()-.5)*d;z[3*i+1]+=(u()-.5)*d;
           z[3*i+2]+=t*(u()-.5);
         }
       }else if(!evolve(z,idx,11,.35+.71*u()))continue;
       double q=lb.run(p,z,73,1.e-14);
       if(q<f*(1.+.1*u())){f=q;y=z;if(q<low)low=q,best=z;}
   }
   if(low>.0011)return {};
   p.force=.002;p.L=best.back();lb.run(p,best,167);
   p.force=0.;lb.run(p,best,414,2.e-17);
   if(p.mdep>=.95*p.eps)lb.run(p,best,444,2.e-17);
   if(p.mdep>=p.eps)return {};
   p.normalize(best);return best;
}
int run(int argc,char**argv){
 init();string out=argv[1];double sec=atof(argv[2]);rng.seed(901452771);
 auto begin=chrono::steady_clock::now();
 auto elapsed=[begin](){return chrono::duration<double>(chrono::steady_clock::now()-begin).count();};
 load_inputs(argc, argv);
 cerr<<"start "<<setprecision(14)<<report(out)<<endl;
 for(int it=0;;it++){
   int hits=0,count=0;
   int mode=it%6;
   vector<int> order;for(int n=8;n<=200;n++)order.push_back(n);
   if(mode%2==0)reverse(order.begin(),order.end());
   if(mode==2||mode==3) shuffle(order.begin(),order.end(),rng);
   for(int n:order){
      Problem p(n);p.force=-1;p.eps=2.e-7;LB lb(p.D);
      double target=e[n].loss()-(.001+.024*sq(u()));
      int src=n;
      if(mode<=1)src=(mode==0?n+1:n-1);
      if(mode==3||mode==4){
         double bias=mode==3?0.:.005;
         if(n==200||e[n+1].loss()-e[n].loss()>e[n].loss()-e[n-1].loss()+bias)src=n-1;
         else src=n+1;
      }
      if(mode==5)src=u()<.65?n-1:n;
      if(src>200)src=n-1;
      V origin=e[src].pick(it<4?11.:3.);
      V raw=src>n?remove_tree(p,lb,origin,target,14):relocate(origin,target,p,lb,9);
      V y=repair(raw,p,lb,8);
      if(!y.empty()){
         double gain=(sq(e[n].loss())-sq(y.back()))/n;
         if(e[n].push(y)){hits++;cerr<<"win "<<n<<" source "<<src<<" gain "<<gain<<" L "<<e[n].loss()<<endl;}
      }
      if(++count%80==0||count==order.size())cerr<<"step "<<it<<" "<<count<<" wins "<<hits<<" score "<<report(out)<<" seconds "<<elapsed()<<endl;
      if(elapsed()>=sec){cerr<<"end "<<report(out)<<endl;return 0;}
   }
 }
}
}  // namespace relay

// Reflect and rotate patches around local principal directions.
namespace extra {
// Reversing an approximately axis-aligned or oblique patch preserves its interior contacts.
// Locate an approximate local symmetry axis through the covariance of centers.
void mirror_patch(V&x,int k){
 int n=x.size()/3, ct=2+int(pow(u(),1.6)*min(n-1,13));
 P ctr=pos(x,k);
 double th=u()*pi,sh=0.25+1.95*u();P dir{cos(th),sin(th)};
 vector<pair<double,int>> idx;
 for(int i=0;i<n;i++){
    P d=pos(x,i)-ctr;
    idx.emplace_back(sq(d.dot(dir))+sh*sh*sq(d.cross(dir)),i);
 }
 sort(idx.begin(),idx.end());
 ctr={0,0};for(int j=0;j<ct;j++)ctr=ctr+pos(x,idx[j].second)*(1./ct);
 double c2=0,s2=0;
 for(int j=0;j<ct;j++){
   P d=pos(x,idx[j].second)-ctr;c2+=d.x*d.x-d.y*d.y;s2+=2*d.x*d.y;
 }
 double phi=.5*atan2(s2,c2)+pi/2*(rng()%2);
 if(u()<.5)phi=round(phi/(pi/4))*pi/4;
 phi+=.075*(u()-.5);
 int type=rng()%10;
 double beta=pi;
 if(type>=8)beta=(u()<.5?-1:1)*(pi/2.+.1*(u()-.5));
 double factor=(u()<.76?1:.1+.8*u());
 for(int j=0;j<ct;j++){
    int i=idx[j].second;P rel=pos(x,i)-ctr,v;double t=x[3*i+2]*alpha;
    if(type<5){
       P axis{cos(phi),sin(phi)};
       v=axis*(2*rel.dot(axis))-rel;
       t=2*phi-pi-t;
    }else{
       v=rel.rot({cos(beta),sin(beta)});t+=beta;
    }
    P loc=ctr+v*factor+rel*(1.-factor);
    x[3*i]=loc.x;x[3*i+1]=loc.y;x[3*i+2]=t/alpha;
 }
}
double wall(){static auto start=chrono::steady_clock::now();return chrono::duration<double>(chrono::steady_clock::now()-start).count();}
int run(int argc,char**argv){
 init();rng.seed(17051736);string name=argv[1];double seconds=atof(argv[2]);
 load_inputs(argc, argv);
 cerr<<setprecision(14)<<report(name)<<endl;
 int loops=0;double ch=0,time_next=20.;
 while(wall()<seconds){
    loops++;
    int n=6+int(pow(u(),1.18)*62);
    double orig=e[n].loss();
    V x=e[n].pick(4.),best=x;
    int passes=12+rng()%65;
    double t0=pow(10.,-6.35+3.*u());
    double drop=(.0006+.013*u())*(n<16?.55:1.);
    Problem p(n);p.eps=8.e-8;p.force=-1.;LB lb(p.D);
    x.back()=orig-drop;
    double curr=lb.run(p,x,86),lo=curr;best=x;
    for(int j=0;j<passes;j++){
       if(u()<.2)x=best,curr=lo;
       V y=x;
       int focal=pickedge(x);
       if(u()<.62){
          auto v=costs(x);double sum=0;
          for(auto& f:v){f=sqrt(f);sum+=f;}
          double t=u()*sum;focal=0;
          while(focal<n-1 && t>v[focal])t-=v[focal++];
       }
       mirror_patch(y,focal);
       if(u()<.19)mirror_patch(y,pickedge(y));
       double temp=t0*pow(.024,(double)j/passes);
       double val=lb.run(p,y,65,1.e-16);
       if(val<=curr-temp*log(max(1.e-18,u()))){
          x=y;curr=lb.run(p,x,80,1.e-16);
          if(curr<lo){best=x;lo=curr;}
          if(lo<1.e-13)break;
       }
    }
    if(lo<.0012){
       V z=improve(p,best,.006,410);
       if(e[n].push(z)){
          double gain=(orig*orig-sq(z.back()))/n; ch+=gain;
          if(gain>1e-8)cerr<<"n "<<n<<" gain "<<gain<<" total "<<ch<<" t "<<wall()<<endl;
       }
    }
    if(wall()>time_next){cerr<<loops<<" steps "<<report(name)<<" t "<<wall()<<endl;time_next+=20.;}
 }
 cerr<<loops<<" solution "<<report(name)<<" t "<<wall()<<endl;
 return 0;
}
}  // namespace extra

int main(int argc, char** argv) {
    if (argc < 5) {
        cerr << "Usage: search {little|flank|seam|strips|warp|relay|extra} "
                "OUT.txt SECONDS IN.txt [IN2.txt ...]\n";
        return 2;
    }
    try {
        const string stage(argv[1]);
        size_t nchar = 0;
        long seconds = stol(argv[3], &nchar);
        if (nchar != strlen(argv[3]) || seconds <= 0 || seconds > INT_MAX)
            throw invalid_argument("Use a positive time limit in seconds");
        for (int i = 4; i < argc; ++i)
            if (string(argv[i]) == argv[2])
                throw invalid_argument("Choose an output path distinct from inputs");
        if (stage == "little") return little::run(argc - 1, argv + 1);
        if (stage == "flank") return flank::run(argc - 1, argv + 1);
        if (stage == "seam") return seam::run(argc - 1, argv + 1);
        if (stage == "strips") return strips::run(argc - 1, argv + 1);
        if (stage == "warp") return warp::run(argc - 1, argv + 1);
        if (stage == "relay") return relay::run(argc - 1, argv + 1);
        if (stage == "extra") return extra::run(argc - 1, argv + 1);
        throw invalid_argument("Unknown search stage");
    } catch (const exception& ex) {
        cerr << ex.what() << '\n';
        return 2;
    }
}
