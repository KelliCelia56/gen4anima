package com.hexanima.npu;

import android.util.Base64;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;
import static com.hexanima.npu.StageFModels.*;

final class StageFHttp {
    private static final int MAX=7*1024*1024;
    private final Semaphore uploads=new Semaphore(1);
    private static final List<String> BASE_HEADER_LIST=Arrays.asList(
        "Content-Type","Authorization","Cache-Control","Pragma","Accept","Accept-Language","X-Requested-With");
    private static final String BASE_ALLOW_HEADERS=String.join(", ",BASE_HEADER_LIST);
    private static final String HEADERS_PRE=
        "Access-Control-Allow-Origin: *\r\n"+
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"+
        "Access-Control-Allow-Headers: ";
    private static final String HEADERS_POST=
        "\r\nAccess-Control-Allow-Private-Network: true\r\n"+
        "Cross-Origin-Resource-Policy: cross-origin\r\n"+
        "Cache-Control: no-store\r\nConnection: close\r\n";
    private static final String PREFIX="/sdapi/v1/";
    private final StageFService owner;
    private final byte[] basic;
    final List<String> bound=new ArrayList<>();
    private final List<ServerSocket> servers=new ArrayList<>();
    private final ThreadPoolExecutor clients=new ThreadPoolExecutor(14,14,20,TimeUnit.SECONDS,
            new ArrayBlockingQueue<>(24),r->new Thread(r,"anima-http"));
    StageFHttp(StageFService owner,String credentials) {
        this.owner=owner;
        if (credentials!=null && !credentials.isEmpty()) {
            if (credentials.indexOf(':')<=0 || credentials.endsWith(":")) throw new IllegalArgumentException();
            basic=Base64.encode(credentials.getBytes(StandardCharsets.UTF_8),Base64.NO_WRAP);
        } else basic=null;
        clients.allowCoreThreadTimeOut(true);
    }
    private void bind(String ip) throws IOException {
        ServerSocket socket=new ServerSocket();
        try {
            socket.setReuseAddress(true);
            socket.bind(new InetSocketAddress(InetAddress.getByName(ip),owner.port),32);
        } catch (IOException e) { socket.close(); throw e; }
        servers.add(socket);
        bound.add((ip.equals("::1")?"[::1]":ip)+":"+owner.port);
    }
    void listen() throws IOException {
        bind(owner.lan?"0.0.0.0":"127.0.0.1");
        if (!owner.lan) {
            try { bind("::1"); }
            catch (IOException e) { StageFService.record("IPv6 unavailable "+e.getClass().getSimpleName()); }
        }
        for (ServerSocket server:servers) new Thread(()->{
            while (!server.isClosed()) {
                try {
                    Socket s=server.accept();
                    try { clients.execute(()->handle(s)); }
                    catch (RejectedExecutionException busy) {
                        try (Socket c=s) { send(c,503,"{\"detail\":\"Busy\"}"); }
                    }
                } catch (IOException e) { if (!server.isClosed()) StageFService.record("accept failure"); }
            }
        },"anima-listen").start();
    }
    void close() {
        for (ServerSocket s:servers) try { s.close(); } catch (IOException ignored) {}
        clients.shutdown();
    }
    private static String line(InputStream in) throws Exception {
        StringBuilder s=new StringBuilder();
        int c;
        while ((c=in.read())!=-1) {
            if (c=='\n') return s.toString();
            if (c!='\r') s.append((char)c);
            if (s.length()>8192) throw new Failure(431,"Header too large");
        }
        throw new EOFException();
    }
    private static int length(String n,int radix) throws Failure {
        try {
            int count=Integer.parseInt(n,radix);
            if (count>=0 && count<=MAX) return count;
        } catch (NumberFormatException ignored) {}
        throw new Failure(413,"Invalid request size");
    }
    private static JSONObject body(InputStream in,Map<String,String> headers,int limit) throws Exception {
        boolean chunks="chunked".equalsIgnoreCase(headers.get("transfer-encoding"));
        check(!headers.containsKey("transfer-encoding") || (chunks && !headers.containsKey("content-length")),
            "Invalid transfer encoding");
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        int pieces=0;
        do {
            int count=chunks?length(line(in).split(";",2)[0],16):length(headers.getOrDefault("content-length","0"),10);
            if (out.size()+count>limit || ++pieces>2048) throw new Failure(413,"Body too large");
            if (count==0) break;
            byte[] bytes=new byte[count];
            new DataInputStream(in).readFully(bytes);
            out.write(bytes);
            if (chunks) check(line(in).isEmpty(),"Invalid chunk");
        } while (chunks);
        return out.size()==0?new JSONObject():new JSONObject(out.toString("UTF-8"));
    }
    private boolean authorized(String header) {
        if (basic==null) return true;
        return header!=null && header.regionMatches(true,0,"Basic ",0,6) &&
            MessageDigest.isEqual(basic,header.substring(6).trim().getBytes(StandardCharsets.US_ASCII));
    }
    private static String allowHeaders(String requested) {
        if (requested==null || requested.isEmpty() || requested.length()>512 || !requested.matches("[A-Za-z0-9_,\\- ]+"))
            return BASE_ALLOW_HEADERS;
        LinkedHashSet<String> seen=new LinkedHashSet<>();
        for (String h:BASE_HEADER_LIST) seen.add(h.toLowerCase(Locale.ROOT));
        StringBuilder sb=new StringBuilder(BASE_ALLOW_HEADERS);
        for (String part:requested.split(",")) {
            String token=part.trim();
            if (token.matches("[A-Za-z0-9_\\-]+") && seen.add(token.toLowerCase(Locale.ROOT)))
                sb.append(", ").append(token);
        }
        return sb.toString();
    }
    private static void send(Socket socket,int code,String result) throws IOException {
        send(socket,code,result,BASE_ALLOW_HEADERS);
    }
    private static void send(Socket socket,int code,String result,String allowHeaders) throws IOException {
        String status=code==200?"OK":code==204?"No Content":code==401?"Unauthorized":code==404?"Not Found":
                code==503?"Service Unavailable":code==409?"Conflict":code>=500?"Internal Server Error":"Bad Request";
        byte[] bytes=result.getBytes(StandardCharsets.UTF_8);
        String cors=HEADERS_PRE+allowHeaders+HEADERS_POST+
                (code==204?"Access-Control-Max-Age: 600\r\nVary: Access-Control-Request-Headers\r\n":"");
        String response="HTTP/1.1 "+code+" "+status+"\r\n"+cors+
                (code==401?"WWW-Authenticate: Basic realm=\"HexAnima\", charset=\"UTF-8\"\r\n":"")+
                (code==204?"":"Content-Type: application/json; charset=utf-8\r\nContent-Length: "+bytes.length+"\r\n")+"\r\n";
        OutputStream out=socket.getOutputStream();
        out.write(response.getBytes(StandardCharsets.US_ASCII)); out.write(bytes); out.flush();
    }
    private void handle(Socket socket) {
        String route="unknown",method="",allow=BASE_ALLOW_HEADERS;
        long start=StageFNative.now();
        try (Socket s=socket) {
            s.setSoTimeout(10000);
            BufferedInputStream in=new BufferedInputStream(s.getInputStream());
            String result; int code=200;
            try {
                String[] request=line(in).split(" ",3);
                check(request.length==3 && request[2].startsWith("HTTP/1."),"Malformed request");
                check(Arrays.asList("GET","POST","OPTIONS").contains(request[0]),"Unsupported method");
                method=request[0];
                String path=request[1].split("\\?",2)[0];
                if (path.equals("/health")) route="health";
                else if (path.startsWith(PREFIX)) {
                    String name=path.substring(PREFIX.length()).replaceFirst("/$","");
                    if (Arrays.asList("sd-models","samplers","schedulers","sd-vae","sd-modules","upscalers",
                            "latent-upscale-modes","loras","options","progress","interrupt","txt2img","extra-single-image").contains(name)) route=name;
                }
                Map<String,String> headers=new HashMap<>();
                int size=0;
                for (String h;!(h=line(in)).isEmpty();) {
                    int p=h.indexOf(':');
                    if ((size+=h.length())>32768) throw new Failure(431,"Headers too large");
                    check(p>0,"Invalid header");
                    String key=h.substring(0,p).trim().toLowerCase(Locale.ROOT);
                    if (key.equals("content-length") || key.equals("authorization")) check(!headers.containsKey(key),"Duplicate header");
                    headers.put(key,h.substring(p+1).trim());
                }
                if (method.equals("OPTIONS")) {
                    allow=allowHeaders(headers.get("access-control-request-headers"));
                    result=""; code=204;
                } else {
                    if (!authorized(headers.get("authorization"))) throw new Failure(401,"Credentials required");
                    boolean upload=method.equals("POST") && route.equals("extra-single-image");
                    if (upload && !uploads.tryAcquire()) throw new Failure(503,"Upload in progress");
                    try { result=method.equals("GET")?get(route):post(route,body(in,headers,upload?MAX:512*1024)); }
                    finally { if (upload) uploads.release(); }
                }
            } catch (Failure e) { code=e.status; result="{\"detail\":"+JSONObject.quote(e.getMessage())+"}"; }
            catch (JSONException e) { code=400; result="{\"detail\":\"Invalid JSON\"}"; }
            catch (EOFException e) { return; }
            catch (Exception e) {
                code=500; result="{\"detail\":\"Local execution failed\"}";
                StageFService.record("ERROR "+e.getClass().getSimpleName());
            }
            send(s,code,result,allow);
            if (!route.equals("progress") && !route.equals("health") || code>=400)
                StageFService.record(method+" "+route+" "+code+" "+(StageFNative.now()-start)+"ms");
        } catch (IOException ignored) { /* client disconnected */ }
    }
    private String get(String name) throws Exception {
        switch (name) {
            case "health":return owner.health().toString();
            case "options":return owner.models.options().toString();
            case "sd-models":return owner.models.catalog().toString();
            case "loras":return owner.models.loras().toString();
            case "progress":return owner.progress().toString();
            case "samplers":return "[{\"name\":\"Euler\",\"aliases\":[\"euler\"],\"options\":{}}]";
            case "schedulers":return "[{\"name\":\"Automatic\",\"label\":\"Automatic\"},{\"name\":\"Discrete\",\"label\":\"Discrete\"}]";
            case "sd-vae":case "sd-modules":
                return "[{\"model_name\":\"Automatic\",\"filename\":\"\"},{\"model_name\":\"taew2_1-npu-w8a16\",\"filename\":\"vae.bin\"},{\"model_name\":\"taew2_1-cpu\",\"filename\":\"taew2_1.safetensors\"}]";
            case "upscalers":return StageFUpscale.names().toString();
            case "latent-upscale-modes":return "[]";
            default:throw new Failure(404,"Unknown endpoint");
        }
    }
    private String post(String name,JSONObject body) throws Exception {
        switch (name) {
            case "options":owner.select(body);return "{}";
            case "interrupt":owner.interruptAndWait();return "{}";
            case "extra-single-image":
                StageFNative.Output enlarged=owner.submit(body,true,false);
                return "{\"image\":\""+Base64.encodeToString(enlarged.png,Base64.NO_WRAP)+"\",\"html_info\":"+
                        JSONObject.quote(enlarged.info.toString())+"}";
            case "txt2img":
                StageFNative.Output out=owner.generate(body);
                String png=Base64.encodeToString(out.png,Base64.NO_WRAP);
                // Whitelist effective parameters. Never reflect proxy metadata.
                return "{\"images\":[\""+png+"\"],\"parameters\":"+out.info+",\"info\":"+JSONObject.quote(out.info.toString())+"}";
            default:throw new Failure(404,"Unknown endpoint");
        }
    }
}
