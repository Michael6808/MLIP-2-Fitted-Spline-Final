#include "ipi.h"

IPI_Socket::IPI_Socket(AnyPotential* potential, std::vector<Configuration>& db,
                       string address, int port, bool is_unix, string f_verbose)
{
    this->potential = potential;
    this->db = db;
    this->f_verbose = f_verbose;

    if (is_unix)
        SOCKET = socket(AF_UNIX, SOCK_STREAM, 0);
    else
        SOCKET = socket(AF_INET, SOCK_STREAM, 0);

    if (SOCKET == -1)
    {
        ERROR("Error creating socket");
        exit(1301);
    }

    if (is_unix)
    {
        serverAddrUnix.sun_family = AF_UNIX;
        strcpy(serverAddrUnix.sun_path, (UNIX_SOCKET_PREFIX + address).c_str());
        if (connect(SOCKET, (struct sockaddr*)&serverAddrUnix, sizeof(serverAddrUnix)) == -1)
        {
            close(SOCKET);
            ERROR("Error connecting to server");
            exit(1302);
        }
    }
    else
    {
        serverAddrInet.sin_family = AF_INET;
        serverAddrInet.sin_port = htons(port);
        serverAddrInet.sin_addr.s_addr = inet_addr(address.c_str());
        if (connect(SOCKET, (struct sockaddr*)&serverAddrInet, sizeof(serverAddrInet)) == -1)
        {
            close(SOCKET);
            ERROR("Error connecting to server");
            exit(1302);
        }
    }
}

IPI_Socket::~IPI_Socket()
{
    if (nat != 0)
    {
        delete[] pos, force;
    }
}

void IPI_Socket::client_server_exchange()
{
    while (true)
    {
        char header[HDRLEN];
        read_data(SOCKET, header, HDRLEN);
        if (f_verbose == "low" || f_verbose == "medium" || f_verbose == "high")
        {
            Message("Received header: " + string(header));
        }

        if (string(header) == message_form("STATUS"))
        {
            char* to_send;
            if (not f_init)
                to_send = (char*) message_form("NEEDINIT").c_str();
            else if (f_data)
            {
                to_send = (char*) message_form("HAVEDATA").c_str();
            }
            else
            {
                to_send = (char*) message_form("READY").c_str();
            }
            write_data(SOCKET, to_send, HDRLEN);
            if (f_verbose == "medium" || f_verbose == "high")
            {
                Message("Sended: " + string(to_send));
            }
        }
        else if (string(header) == message_form("INIT"))
        {
            int rid, initlen;
            read_data(SOCKET, (char*) &rid, 4);
            read_data(SOCKET, (char*) &initlen, 4);
            
            char initstr[initlen];
            read_data(SOCKET, (char*) initstr, initlen);

            if (f_verbose == "low" || f_verbose == "medium" || f_verbose == "high")
            {
                Message("Got initstr: rId: " + to_string(rid) + " initlen: " + to_string(initlen) + " text: " + string(initstr)); 
            }
            f_init = true;
        }
        else if (string(header) == message_form("POSDATA"))
        {
            read_data(SOCKET, (char*) cell, 9 * 8);
            read_data(SOCKET, (char*) icell, 9 * 8);
            
            if (f_verbose == "high")
            {
                Message("Cell info:\n" + to_string(cell[0]) + "   " + to_string(cell[3]) + "   " + to_string(cell[6]) + "\n" +
                        to_string(cell[1]) + "   " + to_string(cell[4]) + "   " + to_string(cell[7]) + "\n" + 
                        to_string(cell[2]) + "   " + to_string(cell[5]) + "   " + to_string(cell[8]));

                Message("Cell info:\n" + to_string(icell[0]) + "   " + to_string(icell[3]) + "   " + to_string(icell[6]) + "\n" +
                        to_string(icell[1]) + "   " + to_string(icell[4]) + "   " + to_string(icell[7]) + "\n" + 
                        to_string(icell[2]) + "   " + to_string(icell[5]) + "   " + to_string(icell[8]));
            }

            read_data(SOCKET, (char*) &nat, 4);

            if (f_verbose == "high")
            {
                Message("Atoms number: " + to_string(nat));
            }

            if (pos_number == 0)
            {
                pos_number = nat * 3;
                select_appropriate_cfg();
                pos = new double[pos_number]{};
                direct_pos = new double[pos_number]{};
                force = new double[pos_number]{};
            } else if (pos_number != nat * 3)
            {
                close(SOCKET);
                ERROR("Atom number changed during i-PI run");
                exit(1303);
            }

            read_data(SOCKET, (char*) pos, pos_number * 8);

            if (f_verbose == "high")
            {
                string pos_info;
                for (int i = 0; i < pos_number; i++) 
                {
                    if ((i + 1) % 3 == 0)
                    { pos_info += to_string(pos[i]) + "\n"; }
                    else
                    { 
                        if (i == 0) pos_info += "\n";
                        pos_info += to_string(pos[i]) + "   "; 
                    }
                }
                Message(pos_info);
            }

            driver();
        }
        else if (string(header) == message_form("GETFORCE"))
        {
            char* to_send;
            to_send = (char*) message_form("FORCEREADY").c_str();
            write_data(SOCKET, (char*) to_send, HDRLEN);
            if (f_verbose == "medium" || f_verbose == "high")
            {
                Message("FORCEREADY sended");
            }

            write_data(SOCKET, (char*) &pot, 8);
            if (f_verbose == "high")
            {
                Message("Potential energy sended");
            }

            write_data(SOCKET, (char*) &nat, 4);
            if (f_verbose == "high")
            {
                Message("Atoms number sended");
            }

            write_data(SOCKET, (char*) force, pos_number * 8);
            if (f_verbose == "high")
            {
                Message("Forces sended");
            }

            write_data(SOCKET, (char*) vir, 9 * 8);
            if (f_verbose == "high")
            {
                Message("Virial sended");
            }

            int retstrlen = 0;
            retstr[0] = 0;
            write_data(SOCKET, (char*) &retstrlen, 4);
            write_data(SOCKET, (char*) retstr, retstrlen);
            if (f_verbose == "high")
            {
                Message("Extras sended");
            }
            f_data = false;
        }
        else if (string(header) == message_form("EXIT"))
        {
            if (f_verbose == "low" || f_verbose == "medium" || f_verbose == "high")
            {
                Message("Received exit message from i-PI. Bye bye!");
            }
            break;
        }
    }
    close(SOCKET);
}

string IPI_Socket::message_ljust(string message, const int message_len, char fill_char)
{
    if (message_len <= message.length())
    {
        return message;
    }

    int padding = message_len - message.length();
    string suffix(padding, fill_char);
    return message + suffix; 
}

string IPI_Socket::message_to_upper(string message)
{
    for (int i = 0; i < message.length(); i++)
    {
        if (message[i] <= 'z' && message[i] >= 'a')
        {
            message[i] += 'A' - 'a';
        }
    }
    return message;
}

string IPI_Socket::message_form(string message)
{
    return (message_ljust(message_to_upper(message)));
}

void IPI_Socket::read_data(int SOCKET, char* buffer, int buffer_size)
{
    int n, nr;

    n = nr = read(SOCKET, buffer, buffer_size);

    while (nr > 0 && n < buffer_size)
    {
        nr = read(SOCKET, &buffer[n], buffer_size);
        if (nr <= 0)
        {
            close(SOCKET);
            ERROR(" @SOCKET:   Error reading from socket: broken connection");
            exit(1304);
        }
        n += nr;
    }
}


void IPI_Socket::write_data(int SOCKET, char* buffer, int buffer_size)
{
    int n;
    n = write(SOCKET, buffer, buffer_size);
    if (n < 0)
    {
        close(SOCKET);
        ERROR(" @SOCKET:   Error writing to socket: broken connection");
        exit(1305);
    }
}


void IPI_Socket::select_appropriate_cfg()
{
    bool cfg_selected = false;
    for (int indx = 0; indx < db.size(); indx++)
    {
        if (nat == db[indx].size()) 
        {   
            cfg = db[indx];
            cfg_selected = true;
        }
    }
    if (cfg_selected == false)
    {
        close(SOCKET);
        ERROR("The configuration with the number of atoms transmitted by the server is missing from the database");
        exit(1306);
    }
}


void IPI_Socket::convert_data_to_internal_units()
{
    for(int indx = 0; indx < 9; indx++)
    {
        cell[indx] = cell[indx] * AUTOA;
        icell[indx] = icell[indx] / AUTOA;
    }

    for(int indx = 0; indx < nat; indx ++)
    {
        pos[3 * indx] = pos[3 * indx] * AUTOA;
        pos[3 * indx + 1] = pos[3 * indx + 1] * AUTOA;
        pos[3 * indx + 2] = pos[3 * indx + 2] * AUTOA;
    }
}


void IPI_Socket::convert_data_to_atomic_units()
{
    pot = pot / HATOEV;
    for(int indx = 0; indx < nat; indx ++)
    {
        force[3 * indx] = force[3 * indx] / HATOEV * AUTOA;
        force[3 * indx + 1] = force[3 * indx + 1] / HATOEV * AUTOA;
        force[3 * indx + 2] = force[3 * indx + 2] / HATOEV * AUTOA;
    }
    for(int indx = 0; indx < 9; indx ++)
    {
        vir[indx] = vir[indx] / HATOEV;
    }
}


void IPI_Socket::pos_to_direct()
{
    for (int indx = 0; indx < nat; indx++) {
        direct_pos[3 * indx] = icell[0] * pos[3 * indx] + icell[1] * pos[3 * indx + 1] + icell[2] * pos[3 * indx + 2];
        direct_pos[3 * indx + 1] = icell[3] * pos[3 * indx] + icell[4] * pos[3 * indx + 1] + icell[5] * pos[3 * indx + 2];
        direct_pos[3 * indx + 2] = icell[6] * pos[3 * indx] + icell[7] * pos[3 * indx + 1] + icell[8] * pos[3 * indx + 2];
    }
}


void IPI_Socket::bring_atoms_to_cell()
{
    for (int indx = 0; indx < nat; indx++) {
        direct_pos[3 * indx] = std::fmod(direct_pos[3 * indx], 1);
        direct_pos[3 * indx + 1] = std::fmod(direct_pos[3 * indx + 1], 1);
        direct_pos[3 * indx + 2] = std::fmod(direct_pos[3 * indx + 2], 1);
    }
}


void IPI_Socket::pos_to_cartesian()
{
    for (int indx = 0; indx < nat; indx++) {
        pos[3 * indx] = cell[0] * direct_pos[3 * indx] + cell[1] * direct_pos[3 * indx + 1] + cell[2] * direct_pos[3 * indx + 2];
        pos[3 * indx + 1] = cell[3] * direct_pos[3 * indx] + cell[4] * direct_pos[3 * indx + 1] + cell[5] * direct_pos[3 * indx + 2];
        pos[3 * indx + 2] = cell[6] * direct_pos[3 * indx] + cell[7] * direct_pos[3 * indx + 1] + cell[8] * direct_pos[3 * indx + 2];
    }
}


void IPI_Socket::driver()
{
    convert_data_to_internal_units();
    pos_to_direct();
    bring_atoms_to_cell();
    pos_to_cartesian();

    int flag = 0;
    for (int indx = 0; indx < 3 * cfg.size(); indx++)
        if (!std::isfinite(pos[indx])) flag = 1;
    if (flag)
    {
        close(SOCKET);
        ERROR("Simulation unstable. Exiting....");
        exit(1308);
    }

    vector<Vector3> forces(nat), positions(nat);
    for (int indx = 0; indx < 3 * cfg.size(); indx ++)
    {
        cfg.force(indx / 3)[indx % 3] = force[indx];
        cfg.pos(indx / 3)[indx % 3] = pos[indx];
    }
    for (int indx = 0; indx < 9; indx++)
    {
        cfg.lattice[indx % 3][indx / 3] = cell[indx];
    }
    try
    {
        potential->CalcEFS(cfg);
        f_data = true;
    }
    catch(const MlipException& e)
    {
        std::cerr << e.What() << std::endl;
        close(SOCKET);
        exit(1315);
    }
    
    pot = cfg.energy;
    for (int indx = 0; indx < 3 * cfg.size(); indx++)
    {
        force[indx] = cfg.force(indx / 3)[indx % 3];
    }
    Matrix3 virial = cfg.stresses;
    for (int indx = 0; indx < 9; indx++)
    {
        vir[indx] = virial[indx / 3][indx % 3];
    }
    convert_data_to_atomic_units();
}
