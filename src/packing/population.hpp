#pragma once
#include "pack.hpp"

// Keep distinct near-optimal feasible candidates for each n.
struct Elite{
 vector<V> pool;
 int seen=0;
 double loss(){return pool[0].back();}
 const V& pick(double bias=1.5){
    int idx=pow(u(),bias)*pool.size();return pool[idx];
 }
 bool push(V x){
    int n=x.size()/3;
    Problem p(n); p.eps=3e-10; V tmp(3*n+1);p.normalize(x);p.eval(x,tmp);
    if(!isfinite(x.back())||x.back()<.45*sqrt(n)||p.mdep>=p.eps*.999)return false;
    seen++;
    double tol=.00016;bool better=pool.empty()||x.back()<loss();
    for(int j=0;j<(int)pool.size();j++){
        if(abs(pool[j].back()-x.back())<tol){
          if(x.back()>=pool[j].back())return false;
          pool.erase(pool.begin()+j);break;
        }
    }
    pool.push_back(x);sort(pool.begin(),pool.end(),[](const V&a,const V&b){return a.back()<b.back();});if(pool.size()>8)pool.pop_back();
    return better;
 }
};
void jitter(V&x,double mac=1){
 int n=x.size()/3;
 double amount=.002+u()*u()*.05;
 for(int i=0;i<n;i++)for(int j=0;j<3;j++)x[3*i+j]+=mac*amount*(u()-.5);
}
int pickedge(const V&x){
 int n=x.size()/3;int k=rng()%n;
 if(u()<.17)return k;
 for(int i=0;i<2+rng()%7;i++){
   int q=rng()%n;
   if(max(abs(x[3*q]),abs(x[3*q+1]))>max(abs(x[3*k]),abs(x[3*k+1])))k=q;
 }
 return k;
}
void mutate(V&x){
 int n=x.size()/3,mode=rng()%10;
 if(mode<3){jitter(x,mode==0?.2:1.4);return;}
 int index=pickedge(x);
 double cx=x[index*3],cy=x[index*3+1];
 if(mode==3||mode==4){
    double rot=(u()-.5)*.22;
    for(int i=0;i<n;i++){
      P t{x[i*3],x[i*3+1]};P y=t.rot({cos(rot),sin(rot)});
      x[i*3]=y.x;x[i*3+1]=y.y;x[i*3+2]+=rot/alpha;
    }
    return;
 }
 if(mode==5){
    double d=u()*.15-.075;
    for(int i=0;i<n;i++)x[i*3]+=d*x[i*3+1];
    return;
 }
 if(mode==6||mode==7){
    double d=u()*.38-.19,a=(u()-.5)*.6;
    for(int i=0;i<n;i++)if(sq(x[i*3]-cx)+sq(x[i*3+1]-cy)<1.01){
       x[i*3+2]+=a;
       x[i*3]+=d*(u()-.5);x[i*3+1]+=d*(u()-.5);
    }
    return;
 }
 double a=u();x[3*index+2]+=(a<.35?pi:a<.65?pi*.5:2*pi*u())/alpha;
 x[3*index]+=.2*(u()-.5);x[3*index+1]+=.2*(u()-.5);
}
V random_grid(int n,double side){
 V x(3*n+1);x.back()=side;
 int nr=max(1,int(sqrt(n*(.55+u()*1.35))+.5));int z=0;
 for(int i=0;i<nr;i++){
    int nc=(n-z+nr-i-1)/(nr-i);
    double a=pi*(u()-.5);
    for(int j=0;j<nc;j++){
        x[3*z]=side*((j+.5)/nc-.5);
        x[3*z+1]=side*((i+.5)/nr-.5);
        x[3*z+2]=((u()<.3?pi*u():a)+pi*((i+j)%2))/alpha;z++;
    }
 }
 return x;
}
void erase_edge(V&x,int n){
 while(x.size()>3*n+1){int i=pickedge(x);x.erase(x.begin()+3*i,x.begin()+3*i+3);}
}
void add_edge(V&x,int n){
 while(x.size()<3*n+1){
    double r=x.back()/2-.26;
    double maxd=-100;P best;
    for(int i=0;i<35;i++){
      P p={r*(u()<.5?1:-1),r*(2*u()-1)};
      if(u()<.5)swap(p.x,p.y);
      double minD=1;
      for(int j=0;j<x.size()/3;j++)minD=min(minD,sq(p.x-x[j*3])+sq(p.y-x[j*3+1]));
      if(minD>maxd)best=p,maxd=minD;
    }
    x.insert(x.end()-1,{best.x,best.y,2*pi*u()/alpha});
 }
}
Elite e[201];

// Atomic snapshots let a subsequent stage resume from an entire population.
double report(const string& path) {
    ofstream file(path + ".tmp");
    file.exceptions(ios::failbit | ios::badbit);
    double score = 0;
    for (int n = 1; n <= 200; ++n) {
        score += sq(e[n].loss()) / n;
        writerow(e[n].pool[0], file);
    }
    file.close();
    if (rename((path + ".tmp").c_str(), path.c_str()) != 0) {
        throw runtime_error("Cannot publish snapshot " + path);
    }
    return score;
}

void load_inputs(int argc, char** argv) {
    for (int i = 3; i < argc; ++i) {
        ifstream f(argv[i]);
        if (!f) throw runtime_error(string("Cannot read ") + argv[i]);
        for (int n = 1; n <= 200; ++n) e[n].push(readrow(n, f));
        string extra;
        if (f >> extra) throw runtime_error("Unexpected trailing rows");
    }
    for (int n = 1; n <= 200; ++n) {
        if (e[n].pool.empty()) {
            throw runtime_error("No feasible input at n=" + to_string(n));
        }
    }
}

// Local relaxation holds the outer neighbourhood fixed.
struct Zone{
 int n,D;double eps=3e-6,force=0,L=0;Tree tree[201];double mdep=0,wall=0;
 int evals=0;
 int movable;V costs;
 Zone(int m,const V&full,vector<int> sel):n(sel.size()),D(3*m),movable(m),costs(n){
    L=full.back();
    for(int i=m;i<n;i++){int k=3*sel[i];tree[i].set(full[k],full[k+1],full[k+2]*alpha);}
 }
 double eval(const V&x,V&g){
    int k=3*n;evals++;fill(costs.begin(),costs.end(),0);
    double f=0,l=L*.5;fill(g.begin(),g.end(),0);mdep=0;wall=0;
    for(int i=0;i<movable;i++)tree[i].set(x[3*i],x[3*i+1],x[3*i+2]*alpha);
    for(int i=0;i<movable;i++){
        int j=3*i;
        Tree &a=tree[i];
        if(max(max(a.xmax,-a.xmin),max(a.ymax,-a.ymin))>l){
            for(int r=0;r<4;r++)for(int s=(r?0:1);s<4;s++){
                P p=a.s[r].p[s];double dx=abs(p.x)-l,dy=abs(p.y)-l;
                if(dx>0){wall=max(wall,dx);f+=dx*dx;double e=copysign(dx,p.x);g[j]+=e;g[j+2]-=e*(p.y-a.o.y)*alpha;costs[i]+=dx*dx;}
                if(dy>0){wall=max(wall,dy);f+=dy*dy;double e=copysign(dy,p.y);g[j+1]+=e;g[j+2]+=e*(p.x-a.o.x)*alpha;costs[i]+=dy*dy;}
            }
        }
        for(int t=i+1;t<n;t++){
            Tree&b=tree[t];
            if((a.o-b.o).norm2()>1.026||a.xmin>b.xmax+eps||a.xmax+eps<b.xmin||a.ymin>b.ymax+eps||a.ymax+eps<b.ymin)continue;
            int h=3*t;
            for(int r=0;r<4;r++){
               auto &p=a.s[r]; if((p.center-b.o).norm2()>sq(.507+rad[r]))continue;
               for(int q=0;q<4;q++){
                 auto &c=b.s[q]; if((p.center-c.center).norm2()>sq(rad[r]+rad[q]+.001))continue;
                 Contact J;if(!J.side(p,c,1,eps)||!J.side(c,p,-1,eps))continue;
                 mdep=max(mdep,J.depth);P z=J.v*(J.depth*J.sign);f+=J.depth*J.depth;
                 g[j]+=z.x;g[j+1]+=z.y;costs[i]+=J.depth*J.depth;costs[t]+=J.depth*J.depth;
                 g[j+2]+=(J.z-a.o).cross(z)*alpha;if(t<movable){g[h]-=z.x;g[h+1]-=z.y;g[h+2]-=(J.z-b.o).cross(z)*alpha;}
               }
            }
        }
    }
    return .5*f;
 }
};

inline P pos(const V&x,int i){return {x[3*i],x[3*i+1]};}
V costs(const V&x){
 int n=x.size()/3;vector<int> seq(n);iota(seq.begin(),seq.end(),0);Zone z(n,x,seq);V g(3*n);z.eval(x,g);return z.costs;
}
bool evolve(V& x,int focal,int trials,double range){
 int n=x.size()/3;
 vector<pair<double,int>> ranks;
 for(int i=0;i<n;i++)ranks.push_back({(pos(x,i)-pos(x,focal)).norm2(),i});
 sort(ranks.begin(),ranks.end());
 int m=0;vector<int>sel;
 for(auto [d,i]:ranks){
    if(d<range*range)m++;
    if(d<sq(range+1.55))sel.push_back(i);
 }
 if(m>12)m=12;
 Zone z(m,x,sel);LB lb(3*m);V w(3*m),g(3*m);
 for(int i=0;i<m;i++)for(int j=0;j<3;j++)w[3*i+j]=x[3*sel[i]+j];
 double mincost=z.eval(w,g);if(mincost<1e-12)return false;
 V best=w;bool got=false;
 for(int t=0;t<trials;t++){
    V y=w;int v=(u()<.57?0:rng()%m);
    int type=rng()%12;
    if(type<3){
       double a=(u()<.5?-1:1)*(.10+u()*.4);
       y[3*v+2]+=a/alpha;
       y[3*v]+=u()*.16-.08;y[3*v+1]+=u()*.16-.08;
    }else if(type<6){
       double a=u()*2*pi;
       if(u()<.5)a=round(a/(pi*.5))*(pi*.5)+(u()<.5?-1:1)*.411;
       y[3*v+2]=a/alpha;
    }else if(type<10){
       double a=(u()<.5?-1:1)*(.08+u()*.5);
       for(int i=0;i<m;i++){
          if(u()<.33&&i!=v)continue;
          y[3*i+2]+=(u()<.6?a:-a)/alpha;
          y[3*i]+=(u()-.5)*.24;y[3*i+1]+=(u()-.5)*.24;
       }
    }else{
       double a=(u()-.5)*.85;
       P c=pos(w,v);
       for(int i=0;i<m;i++){
           P moved=c+(pos(w,i)-c).rot({cos(a),sin(a)});
           y[3*i]=moved.x;y[3*i+1]=moved.y;y[3*i+2]+=a/alpha;
       }
    }
    double f=lb.run(z,y,28,1e-17);
    if(f<mincost*.9999){
       bool ok=true;
       for(int i=0;i<m;i++)if((pos(w,i)-pos(y,i)).norm2()>.24)ok=false;
       if(ok){mincost=f;best=y;got=true;}
       if(mincost<1e-9)break;
    }
 }
 if(got)for(int i=0;i<m;i++)for(int j=0;j<3;j++)x[3*sel[i]+j]=best[3*i+j];
 return got;
}
V press(const V&seed,double delta,int rounds,int trials){
 int n=seed.size()/3;
 Problem p(n);LB lb(p.D);p.force=-1;
 V x=seed;
 x.back()-=delta;
 double f=lb.run(p,x,130,1e-14);
 V top=x;double low=f;
 for(int it=0;it<rounds;it++){
    if(low<1e-11)break;
    auto weights=costs(x);double s=0;
    for(double&v:weights){v=sqrt(v);s+=v;}
    double pick=u()*s;int j=0;while(j<n-1&&pick>weights[j]){pick-=weights[j];j++;}
    V y=x;
    double radius=.25+u()*.82;
    if(evolve(y,j,trials,radius)){
       double val=lb.run(p,y,58,1e-14);
       if(val<f){f=val;x=y;if(f<low)top=x,low=f;}
    }else if(it%3==0){
       int k=3*j;double a=(u()-.5)*.5;
       y[k+2]+=a/alpha;y[k]+=(u()-.5)*.14;y[k+1]+=(u()-.5)*.14;
       double val=lb.run(p,y,55,1e-14);
       if(val<f*(1+.04*u())){f=val;x=y;if(f<low)top=x,low=f;}
    }
 }
 x=top;
 p.force=.003;p.L=x.back();lb.run(p,x,150);
 p.force=0;lb.run(p,x,450,5e-16);
 if(p.mdep>=p.eps*.98)return seed;
 p.normalize(x);
 if(x.back()>=seed.back())return seed;
 return x;
}

V remove_tree(Problem&p,LB&lb,const V &orig,double target,int tries){
  V x=orig;int n=x.size()/3;
  x.back()=target;Problem q(n);LB rb(q.D);q.force=-1;rb.run(q,x,65);
  auto c=costs(x);
  vector<pair<double,int>> ranks;
  for(int i=0;i<n;i++){
     double w=c[i]+1e-13;
     for(int j=0;j<n;j++)if(i!=j&&(pos(x,i)-pos(x,j)).norm2()<.5)w+=.37*c[j];
     ranks.push_back({-w*(.7+.6*u()),i});
  }
  sort(ranks.begin(),ranks.end());V best;double bv=100;
  for(int t=0;t<min(n,tries);t++){
     V y=x;int index=ranks[t].second;y.erase(y.begin()+3*index,y.begin()+3*index+3);
     p.force=-1;double val=lb.run(p,y,43);
     if(val<bv){best=y;bv=val;}
     if(bv<1.e-7)break;
  }
  return best;
}
V insert(Problem&p,LB&lb,const V &orig,double target,int tries){
  V x=orig;int n=x.size()/3;x.back()=target;
  vector<pair<double,V>> pool;
  vector<int> seq(n+1);iota(seq.begin(),seq.end(),0);
  V full=x;full.insert(full.begin(),{0,0,0});
  Zone z(1,full,seq); LB ins(3);V g(3);
  for(int t=0;t<900;t++){
      double w=(target-.45)/2;
      double a=u()*2*pi;
      if(u()<.5)a=x[(rng()%n)*3+2]*alpha+pi*(rng()%2)+(u()-.5)*.22;
      V pv={w*(2*u()-1),w*(2*u()-1),a/alpha};
      if(u()<.60)pv[rng()%2]=(u()<.5?-1:1)*(w-u()*.23);
      double val=z.eval(pv,g);
      pool.emplace_back(val,pv);
  }
  sort(pool.begin(),pool.end());
  vector<pair<double,V>> ops;
  for(int t=0;t<35;t++){
    V v=pool[t].second;double val=ins.run(z,v,22);
    bool ok=true;for(auto& w:ops)if((pos(v,0)-pos(w.second,0)).norm2()<.01)ok=false;
    if(ok)ops.emplace_back(val,v);
  }
  sort(ops.begin(),ops.end());
  V best;double bv=1e9;
  for(int j=0;j<min(tries,int(ops.size()));j++){
     V y=x;y.insert(y.end()-1,ops[j].second.begin(),ops[j].second.end());
     p.force=-1;double val=lb.run(p,y,73);
     if(val<bv){best=y;bv=val;}
     if(bv<1e-9)break;
  }
  return best;
}
