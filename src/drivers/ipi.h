/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 *
 */

#ifndef MLIP_IPI_INTERFACE_H
#define MLIP_IPI_INTERFACE_H

#include "../mlip_wrapper.h"
#include "../mlip.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <unistd.h>
#include <errno.h>
#include <sys/select.h>
#include <algorithm>

#define HDRLEN 12
#define AUTOA 0.52917721
#define HATOEV 27.2113961317875

using namespace std;

class IPI_Socket
{
private:
    int SOCKET;
    sockaddr_in serverAddrInet{};
    sockaddr_un serverAddrUnix{};
    string UNIX_SOCKET_PREFIX = "/tmp/ipi_";
    bool f_init=false, f_data=false;
    std::string f_verbose;
    int nat = 0, pos_number = 0;
    std::vector<Configuration> db;
    Configuration cfg;
    AnyPotential* potential;
    double pot = 0.0;
    double cell[9]{}, icell[9]{}, vir[9]{};
    double *pos, *force, *direct_pos;
    char retstr[1]{};
protected:

public:
    IPI_Socket(AnyPotential* potential, std::vector<Configuration>& db, 
               std::string address="localhost", int port=123456, bool is_unix=false, std::string f_verbose = "quiet");
    ~IPI_Socket();
    void client_server_exchange();
    std::string message_ljust(std::string message, const int message_len = HDRLEN, char fill_char=' ');
    std::string message_to_upper(std::string message);
    std::string message_form(string message);
    void read_data(int SOCKET, char* buffer, int buffer_size);
    void write_data(int SOCKET, char* buffer, int buffer_size);
    void driver();
    void select_appropriate_cfg();
    void pos_to_direct();
    void pos_to_cartesian();
    void bring_atoms_to_cell();
    void convert_data_to_internal_units();
    void convert_data_to_atomic_units();
};

#endif
