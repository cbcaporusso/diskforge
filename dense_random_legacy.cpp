#include <cmath> 
#include <iostream> //for in/out
#include <iomanip> //for setw()
#include <fstream> 
//#include "randomg.h"
#include <cstdlib>
#include <ctime>
#include "Disk_PBC.h"		// for class Directory
#include "Cells_2D_PBC.h"	// for class Directory
#include "Utils.h"

using namespace std;


/****************** Global parameters ******************/
const double PI = 4.0 * atan(1.0);
//int N = 1024*1024; //total number of disks
int N = 64*64; //total number of disks
const int MAX_DISKS = N;
const double PF_in = 0.500; //initial packin fraction (<=.5)
const double PF_end = 0.600;
double PF;
const double r_end = 0.5;
const double box = sqrt(PI*N*r_end*r_end/PF_end); //size of the square box
double r = sqrt(PF_in*box*box/(N*PI)); //initial radius
//double seed;

const int G = 1; //number of independent simulations

//double delta = 1./(r*10000.); //elementary displacement
double delta( double r ){
	return 2.*r;
}
//double epsilon = 1./(r*50000.); //compression step 0.00001
double epsilon( double r , double A ){
	return 1./(A*r) - 1./(A*r_end) + 0.000005;
}

int *overlaps = new int[N];
int n_overlaps;
/*******************************************************/

/******* Memory allocation for the configuration *******/
Disk_PBC *conf = new Disk_PBC[MAX_DISKS]; //x & y-coordinate of disks
Disk_PBC *old_conf = new Disk_PBC[MAX_DISKS]; //x & y-coordinate of disks
/*******************************************************/

/*************************Files*************************/

/*******************************************************/


int main( int argc, char *argv[] ) {

	int n, i, j, p, ii, jj, pp;
	int label, label1, label2;
	double dx, dy;
	double d;
	double eps;
	char config_file_name[60];
	double cell_size = box/(int)(box);
	int n_cells = (int)(box/cell_size);
	Cells_2D_PBC cells(cell_size,cell_size,n_cells,n_cells,MAX_DISKS);
	cells.MAX_NEIGHBORS = (int)(ceil(100.*cell_size/(2.*sqrt(3.)*r*r)));
	std::cout<<" * Box = "<<box<<std::endl;
	std::cout<<" * Number of cells = "<<n_cells<<"^2 = "<<n_cells*n_cells<<std::endl;
	std::cout<<" * Cell size = "<<cell_size<<std::endl;

	/*** Take a random seed ***/
	//cout<<"Enter a seed: ";
	//cin >> seed;

	time_t current_time = time(0);
	int seed = static_cast<int>(current_time);
	srand(seed); // set the seed to the current time
	/**************************/

	/*** Initial configuration ***/
	int choice = 1;
	if (argc<2) {
		cout<<"No input files. Initial configuration will be built at random."<<endl;
		choice = 2;
	}
	else {
		while (choice!=1 && choice!=2) {
			cout<<"Choose initial configuration."<<endl<<"1 to read it from <"<<argv[1]<<">, 2 to build it (random comfiguration): ";
			cin>>choice;
		}
	}

	if (choice==1) {
		N = Read_conf(argv[1],conf,box,cells);
		if (N>MAX_DISKS) {
			cout<<"ERROR. Too many disks!!"<<endl;
			exit(1);
		}
	}
	else if (choice==2) {
		Random_conf(conf,N,r,box,cells);
	}

	r = conf[0].r;
	for (i=0;i<N;i++) {
//		cout<<i<<": ( "<<conf[i].x<<" , "<<conf[i].y<<" )"<<endl;
		if (r!=conf[i].r) {
			cout<<"ERROR. Different radii."<<endl;
			exit(1);
		}
//		r = conf[i].r;
//		old_conf[i] = conf[i];
	}

//	r = r*9./10.;
	for (i=0;i<N;i++) {
		conf[i].r = r;
		old_conf[i] = conf[i];
	}

	PF = N*PI*r*r/(box*box);
	cout<<"Random configuration of "<<N<<" non-overlapping disks of radius "<<r<<" in a box of size "<<box<<" ("<<PF<<") - ";
	/*** Looking for overlaps ***/
	Overlaps(conf,N,cells,overlaps);
	cout<<overlaps[0]<<" overlaps"<<endl;
//	for (i=1;i<=overlaps[0];i++) cout<<" "<<overlaps[i];
//	cout<<endl;
	/*****************************/

	do {

		cout<<"r = "<<r;
		eps = epsilon(r,5000.);
		r = r + eps;
		if (r>r_end) r=r_end;
		cout<<" -> "<<r<< " ("<<eps<<"): ";

		for (i=0;i<N;i++) conf[i].r = r;
		PF = N*PI*r*r/(box*box);
		cells.MAX_NEIGHBORS = (int)(ceil(100.*cell_size/(2.*sqrt(3.)*r*r)));

		sprintf(config_file_name,"EQ_N%d_PF%lf.txt",N,PF);

		/*** Looking for overlaps ***/
		Overlaps(conf,N,cells,overlaps);
		cout<<overlaps[0]<<" overlaps"<<endl;
//		for (i=1;i<=overlaps[0];i++) cout<<" "<<overlaps[i];
//		cout<<endl;
		/****************************/

		int *neighs_list = new int[cells.MAX_NEIGHBORS];
		for (i=1;i<=overlaps[0];i++) {
//			std::cout<<i<<std::endl;
			p = overlaps[i];

//			cout<<" * "<<i<<": "<<p<<endl;
			cells.List_of_neighs(p,neighs_list);
			for (j=1;j<=neighs_list[0];j++) {
				pp = neighs_list[j];
//				cout<<"    - ("<<conf[pp].x<<","<<conf[pp].y<<")";
				n_overlaps = 1;
				while (n_overlaps>0) {
					cells.Remove_disk(pp);
					//choose a displacement
					dx = ((rand()/double(RAND_MAX))*2.-1.)*delta(r);
					dy = ((rand()/double(RAND_MAX))*2.-1.)*delta(r);
					//move neighbor
					conf[pp].Set_point(old_conf[pp].x+dx,old_conf[pp].y+dy,r,box);
//					cout<<"->("<<conf[pp].x<<","<<conf[pp].y<<")";
//					if (conf[pp].x<0 || conf[pp].x>=box || conf[pp].y<0 || conf[pp].y>=box) cout<<"x: "<<old_conf[pp].x<<" -> "<<conf[pp].x<<", y: "<<old_conf[pp].y<<" -> "<<conf[pp].y<<endl;
					cells.Add_disk(conf[pp],pp);
					n_overlaps = CountOvs(conf,pp,cells);
				}
//				cout<<endl;
			}
//			cout<<" * done."<<endl;
//			Print_disk_file(N,conf,config_file_name);
		}
//		delete[] neighs_list;

//		std::cout<<"Minimum distance between disk: "<<Min_distance(conf,N,box,cells)<<std::endl;

		for (i=0;i<N;i++) old_conf[i] = conf[i];

	} while (r<r_end);
	
	Print_disk_file(N,conf,config_file_name);

	return 0;
}
