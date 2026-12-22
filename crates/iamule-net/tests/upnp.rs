//! UPnP, without a router: one that offers only `WANPPPConnection` (PPPoE fiber),
//! faked on the loopback interface, must be asked about that service; and the
//! router must be given the address this PC reaches it from.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use igd_next::{PortMappingProtocol, SearchOptions, aio::tokio::search_gateway};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UdpSocket};

const SERVICE: &str = "urn:schemas-upnp-org:service:WANPPPConnection:1";

#[tokio::test]
async fn a_pppoe_router_is_asked_about_its_own_service() {
    let http = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http.local_addr().unwrap();
    let ssdp = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let ssdp_addr = ssdp.local_addr().unwrap();
    tokio::spawn(async move {
        let mut buf = [0; 1500];
        let (_, from) = ssdp.recv_from(&mut buf).await.unwrap();
        let reply = format!("HTTP/1.1 200 OK\r\nLOCATION: http://{http_addr}/desc.xml\r\n\r\n");
        ssdp.send_to(reply.as_bytes(), from).await.unwrap();
    });
    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = requests.clone();
    tokio::spawn(async move {
        loop {
            let (stream, _) = http.accept().await.unwrap();
            tokio::spawn(serve(stream, seen.clone()));
        }
    });

    let mut options = SearchOptions::default();
    options.bind_addr = "127.0.0.1:0".parse().unwrap();
    options.broadcast_address = ssdp_addr;
    // igd-next distrusts a gateway on loopback unless told otherwise.
    options.allowed_gateway_ips = vec![http_addr.ip()];
    let gateway = search_gateway(options).await.unwrap();

    let local: SocketAddr = "192.168.1.2:4999".parse().unwrap();
    gateway.get_external_ip().await.unwrap();
    gateway
        .add_port(PortMappingProtocol::TCP, 4999, local, 60, "test")
        .await
        .unwrap();
    gateway
        .remove_port(PortMappingProtocol::TCP, 4999)
        .await
        .unwrap();

    let requests = requests.lock().unwrap();
    let actions = [
        "GetExternalIPAddress",
        "AddPortMapping",
        "DeletePortMapping",
    ];
    assert_eq!(requests.len(), actions.len());
    for (request, action) in requests.iter().zip(actions) {
        let header = format!("soapaction: \"{SERVICE}#{action}\"").to_lowercase();
        assert!(request.to_lowercase().contains(&header), "{request}");
        assert!(request.contains(&format!("=\"{SERVICE}\"")), "{request}");
    }
}

/// libp2p-upnp must use the version of igd-next that the test above covers.
#[test]
fn there_is_only_one_igd_next() {
    let lock = include_str!("../../../Cargo.lock");
    assert_eq!(lock.matches("name = \"igd-next\"").count(), 1);
}

async fn serve(mut stream: TcpStream, requests: Arc<Mutex<Vec<String>>>) {
    let mut data = Vec::new();
    let mut buf = [0; 4096];
    let request = loop {
        let n = stream.read(&mut buf).await.unwrap();
        data.extend_from_slice(&buf[..n]);
        let text = String::from_utf8_lossy(&data).into_owned();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let length = head.to_lowercase().lines().find_map(|line| {
                line.strip_prefix("content-length:")?
                    .trim()
                    .parse::<usize>()
                    .ok()
            });
            if body.len() >= length.unwrap_or(0) {
                break text;
            }
        }
        if n == 0 {
            return;
        }
    };
    let body = if request.starts_with("GET /desc.xml") {
        format!(
            "<root><device><serviceList><service><serviceType>{SERVICE}</serviceType>\
             <controlURL>/control</controlURL><SCPDURL>/scpd.xml</SCPDURL>\
             </service></serviceList></device></root>"
        )
    } else if request.starts_with("GET /scpd.xml") {
        scpd()
    } else {
        let action = [
            "GetExternalIPAddress",
            "AddPortMapping",
            "DeletePortMapping",
        ]
        .into_iter()
        .find(|action| request.contains(&format!("#{action}\"")))
        .unwrap_or_default();
        requests.lock().unwrap().push(request.clone());
        format!(
            "<s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\"><s:Body>\
             <u:{action}Response xmlns:u=\"{SERVICE}\">\
             <NewExternalIPAddress>203.0.113.7</NewExternalIPAddress>\
             </u:{action}Response></s:Body></s:Envelope>"
        )
    };
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await.unwrap();
}

/// The arguments the router says each action takes.
fn scpd() -> String {
    let action = |name: &str, arguments: &[&str]| {
        let arguments: String = arguments
            .iter()
            .map(|a| format!("<argument><name>{a}</name><direction>in</direction></argument>"))
            .collect();
        format!("<action><name>{name}</name><argumentList>{arguments}</argumentList></action>")
    };
    let mapping = ["NewRemoteHost", "NewExternalPort", "NewProtocol"];
    let add = [
        "NewRemoteHost",
        "NewExternalPort",
        "NewProtocol",
        "NewInternalPort",
        "NewInternalClient",
        "NewEnabled",
        "NewPortMappingDescription",
        "NewLeaseDuration",
    ];
    format!(
        "<scpd><actionList>{}{}</actionList></scpd>",
        action("AddPortMapping", &add),
        action("DeletePortMapping", &mapping),
    )
}

/// A PC with virtual adapters (Hyper-V, WSL) listens on their private addresses
/// too; the router must be given the address this PC reaches it from, whichever
/// listen address comes first.
#[test]
fn the_router_forwards_to_the_address_that_reaches_it() {
    let router = "127.0.0.1:5431".parse().unwrap();
    let virtual_adapter = "172.17.96.1:4664".parse().unwrap();
    assert_eq!(
        libp2p::upnp::internal_client(router, virtual_adapter),
        "127.0.0.1:4664".parse().unwrap()
    );
}
