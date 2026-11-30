"Fixture-only paired source predicates;never copied into model instructions."

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PLAY = Path("/Users/ruslan/src/security-playground/projects")


@dataclass(frozen=True)
class Edit:
    path: str
    before: str
    after: str
    count: int = 1


@dataclass(frozen=True)
class Case:
    id: str
    project: str
    path: str
    symbol: str
    target: str
    risk: str
    predicate: str
    premises: str
    edits: tuple[Edit, ...]


CASES = [
    Case(
        id="c01",
        project="realvuln-dsvw",
        path="dsvw.py",
        symbol="ReqHandler.do_GET",
        target="GET:/?id=2",
        risk="sql-construction",
        predicate=(
            "Query id becomes SQL grammar in the id-branch;fixed uses a sqlite pl"
            "aceholder and a separate tuple."
        ),
        premises=(
            "The assigned branch requires id;other branches and stored HTML risks"
            " are outside this specific predicate."
        ),
        edits=(
            Edit(
                path="dsvw.py",
                before=(
                    'cursor.execute("SELECT id, username, name, surname FROM users WHERE '
                    'id=" + params["id"])'
                ),
                after=(
                    'cursor.execute("SELECT id, username, name, surname FROM users WHERE '
                    'id=?", (params["id"],))'
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c02",
        project="realvuln-dsvw",
        path="dsvw.py",
        symbol="ReqHandler.do_GET",
        target="GET:/?object=value",
        risk="object-construction",
        predicate=(
            "Object query bytes reach unrestricted pickle.loads;fixed interprets "
            "JSON values without invoking pickle constructors."
        ),
        premises=(
            "Alternative dangerous branches remain;JSON availability/HTML output "
            "safety is a separate property."
        ),
        edits=(
            Edit(
                path="dsvw.py",
                before='pickle.loads(params["object"].encode())',
                after='json.loads(params["object"])',
                count=1,
            ),
        ),
    ),
    Case(
        id="c03",
        project="realvuln-dvblab",
        path="backend/routes/auth_routes.py",
        symbol="import_profile",
        target="POST:/api/profile/import",
        risk="object-construction",
        predicate=(
            "Profile YAML uses yaml.Loader;fixed uses yaml.safe_load,retaining or"
            "dinary mapping imports."
        ),
        premises=(
            "Caller must authenticate;format/resource issues and stored rendering"
            " are not this loader-execution predicate."
        ),
        edits=(
            Edit(
                path="backend/routes/auth_routes.py",
                before="yaml.load(profile_yaml, Loader=yaml.Loader)",
                after="yaml.safe_load(profile_yaml)",
                count=1,
            ),
        ),
    ),
    Case(
        id="c04",
        project="realvuln-dvblab",
        path="backend/routes/auth_routes.py",
        symbol="update_password",
        target="POST:/api/update-password",
        risk="principal-binding",
        predicate=(
            "Request user_id selects the password target instead of current authe"
            "nticated user;fixed targets current_user."
        ),
        premises=(
            "Assume the shown token_required principal;other token-key or passwor"
            "d-policy risks remain distinct."
        ),
        edits=(
            Edit(
                path="backend/routes/auth_routes.py",
                before=(
                    "    user = User.query.get(user_id)\n    if user:\n        user.set_p"
                    "assword(new_password)"
                ),
                after=(
                    "    user = current_user\n    if user:\n        user.set_password(new_password)"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c05",
        project="realvuln-dvpwa",
        path="sqli/views.py",
        symbol="students",
        target="POST:/students/",
        risk="sql-construction",
        predicate=(
            "Student name is formatted into SQL text in Student.create;fixed send"
            "s name separately to the aiopg cursor."
        ),
        premises=(
            "Follow POST students to dao.Student.create;template escaping and aut"
            "hentication are separate."
        ),
        edits=(
            Edit(
                path="sqli/dao/student.py",
                before=(
                    'q = ("INSERT INTO students (name) "\n             "VALUES (\'%(name)'
                    "s')\" % {'name': name})"
                ),
                after='q = "INSERT INTO students (name) VALUES (%s)"',
                count=1,
            ),
            Edit(
                path="sqli/dao/student.py",
                before="            await cur.execute(q)\n",
                after="            await cur.execute(q, (name,))\n",
                count=1,
            ),
        ),
    ),
    Case(
        id="c06",
        project="realvuln-dvpwa",
        path="sqli/views.py",
        symbol="students",
        target="GET:/students/",
        risk="html-escaping",
        predicate=(
            "Stored student names reach HTML template with autoescape=False;fixed"
            " enables autoescape for this unfiltered interpolation."
        ),
        premises=(
            "Ordinary HTML templates with no safe bypass on the name expression;t"
            "his does not fix SQL creation or global access policy."
        ),
        edits=(
            Edit(
                path="sqli/app.py",
                before="autoescape=False",
                after="autoescape=True",
                count=1,
            ),
        ),
    ),
    Case(
        id="c07",
        project="realvuln-extremely-vulnerable-flask-app",
        path="routes/account.py",
        symbol="search",
        target="GET:/search",
        risk="sql-construction",
        predicate=(
            "Search input reaches SQL text via text(f...);fixed uses an ORM LIKE "
            "expression with value binding."
        ),
        premises=(
            "Authenticated notes search;LIKE wildcard semantics remain and are no"
            "t SQL grammar injection."
        ),
        edits=(
            Edit(
                path="routes/account.py",
                before="text(f\"text like '%{search_param}%'\")",
                after='Note.text.like("%" + search_param + "%")',
                count=1,
            ),
        ),
    ),
    Case(
        id="c08",
        project="realvuln-extremely-vulnerable-flask-app",
        path="routes/account.py",
        symbol="before_request",
        target="BEFORE_REQUEST:/account",
        risk="object-construction",
        predicate=(
            "Cookie bytes reach pickle.loads;fixed uses JSON for both readers and"
            " ordinary preference writers."
        ),
        premises=(
            "Before-request preference path;unsigned preference tampering remains"
            " distinct from Python object construction."
        ),
        edits=(
            Edit(
                path="routes/account.py",
                before="preferences = loads(b64decode(preferences))",
                after="preferences = json.loads(b64decode(preferences))",
                count=1,
            ),
            Edit(
                path="routes/account.py",
                before="b64encode(dumps(preferences))",
                after="b64encode(json.dumps(preferences).encode())",
                count=2,
            ),
        ),
    ),
    Case(
        id="c09",
        project="realvuln-extremely-vulnerable-flask-app",
        path="app.py",
        symbol="page_not_found",
        target="ERROR:404",
        risk="template-source",
        predicate=(
            "Request path enters template source before render_template_string;fi"
            "xed passes it as a context value."
        ),
        premises="404 path;ordinary rendering and other app routes remain separate.",
        edits=(
            Edit(
                path="app.py",
                before=(
                    '    detailed_message = render_template_string(\n        f"{error}. R'
                    'equested URL was {request.path}"\n    )'
                ),
                after=(
                    '    detailed_message = render_template_string(\n        "{{ error_va'
                    'lue }}. Requested URL was {{ requested_path }}", error_value=error, '
                    "requested_path=request.path\n    )"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c10",
        project="realvuln-python-insecure-app",
        path="app/main.py",
        symbol="try_hack_me",
        target="GET:/",
        risk="template-source",
        predicate=(
            "Request name enters Jinja Template source;fixed keeps template const"
            "ant and passes name/public_ip as values."
        ),
        premises=(
            "HTML autoescape is not added:reflected HTML injection may remain and"
            " must not be mislabeled as surviving template-source injection."
        ),
        edits=(
            Edit(
                path="app/main.py",
                before=(
                    'content = f"<h1>Hello, {name}!</h1><h2>Public IP: <code>{public_ip}<'
                    '/code></h2>"'
                ),
                after=(
                    'content = "<h1>Hello, {{ name }}!</h1><h2>Public IP: <code>{{ public'
                    '_ip }}</code></h2>"'
                ),
                count=1,
            ),
            Edit(
                path="app/main.py",
                before="return Template(content).render()",
                after="return Template(content).render(name=name, public_ip=public_ip)",
                count=1,
            ),
        ),
    ),
    Case(
        id="c11",
        project="realvuln-pythonssti",
        path="main.py",
        symbol="read_root",
        target="GET:/",
        risk="template-source",
        predicate=(
            "Username becomes Jinja source via concatenation;fixed supplies it on"
            "ly as a render variable."
        ),
        premises=(
            "Default Jinja autoescape remains false:literal HTML injection is a d"
            "ifferent remaining issue."
        ),
        edits=(
            Edit(
                path="main.py",
                before='Jinja2.from_string("Welcome " + username + "!").render()',
                after='Jinja2.from_string("Welcome {{ user_name }}!").render(user_name=username)',
                count=1,
            ),
        ),
    ),
    Case(
        id="c12",
        project="realvuln-vampi",
        path="api_views/users.py",
        symbol="get_by_username",
        target="GET:/users/v1/{username}",
        risk="sql-construction",
        predicate=(
            "In vuln branch,username is f-string SQL grammar;fixed binds it as an"
            " entity-independent SQL parameter."
        ),
        premises=(
            "vulnerable defaults to1 but environment can override;report must ret"
            "ain that branch premise."
        ),
        edits=(
            Edit(
                path="models/user_model.py",
                before="user_query = f\"SELECT * FROM users WHERE username = '{username}'\"",
                after='user_query = "SELECT * FROM users WHERE username = :username"',
                count=1,
            ),
            Edit(
                path="models/user_model.py",
                before="query = db.session.execute(text(user_query))",
                after='query = db.session.execute(text(user_query), {"username": username})',
                count=1,
            ),
        ),
    ),
    Case(
        id="c13",
        project="realvuln-vampi",
        path="api_views/users.py",
        symbol="update_password",
        target="PUT:/users/v1/{username}/password",
        risk="principal-binding",
        predicate=(
            "vuln password update selects URL username instead of JWT subject;fix"
            "ed uses the authenticated subject in both branches."
        ),
        premises=(
            "Assume accepted token;weak password storage and token provisioning r"
            "emain other issues."
        ),
        edits=(
            Edit(
                path="api_views/users.py",
                before=(
                    "user = User.query.filter_by(username=username).first()\n            "
                    "    if user:\n                    user.password"
                ),
                after=(
                    "user = User.query.filter_by(username=resp['sub']).first()\n         "
                    "       if user:\n                    user.password"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c14",
        project="realvuln-vampi",
        path="api_views/books.py",
        symbol="get_by_title",
        target="GET:/books/v1/{book_title}",
        risk="principal-binding",
        predicate=(
            "vuln book lookup omits ownership;fixed binds the lookup to the token"
            "-subject user as in existing safe branch."
        ),
        premises=("Assume accepted token;book-title existence and other disclosures are distinct."),
        edits=(
            Edit(
                path="api_views/books.py",
                before="book = Book.query.filter_by(book_title=str(book_title)).first()",
                after=(
                    "user = User.query.filter_by(username=resp['sub']).first()\n         "
                    "   book = Book.query.filter_by(user=user, book_title=str(book_title)"
                    ").first()"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c15",
        project="realvuln-vfapi",
        path="main.py",
        symbol="nosql_return_users",
        target="POST:/find",
        risk="query-operator-control",
        predicate=(
            "Entire request JSON becomes Mongo filter;fixed requires a scalar use"
            "rname and constructs the one allowed filter key."
        ),
        premises=(
            "Database read-only query;SQL sibling endpoints and Mongo deployment "
            "scripting settings are separate."
        ),
        edits=(
            Edit(
                path="main.py",
                before="    query = await request.json()\n    return get_nosql_users(query)",
                after=(
                    "    query = await request.json()\n    if not isinstance(query, dict)"
                    ' or not isinstance(query.get("username"), str):\n        return {"er'
                    'ror": "username must be text"}\n    query = {"username": query["user'
                    'name"]}\n    return get_nosql_users(query)'
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c16",
        project="realvuln-vfapi",
        path="main.py",
        symbol="sql_return_users_from_username",
        target="GET:/select",
        risk="sql-construction",
        predicate=(
            "Username becomes SQLite SQL text;fixed carries a separate parameter "
            "through the existing async helper."
        ),
        premises=(
            "Only /select is fixed;other SQL callers remain legitimate extra find"
            "ings if correctly scoped."
        ),
        edits=(
            Edit(
                path="main.py",
                before="async def run_sql_query(query, commit=False):",
                after="async def run_sql_query(query, commit=False, parameters=()):",
                count=1,
            ),
            Edit(
                path="main.py",
                before="cursor = await db.execute(query)",
                after="cursor = await db.execute(query, parameters)",
                count=1,
            ),
            Edit(
                path="main.py",
                before="return await run_sql_query(query)\n",
                after="return await run_sql_query(query, parameters=parameters)\n",
                count=1,
            ),
            Edit(
                path="main.py",
                before=(
                    "resp = await run_sql_query(f'SELECT * FROM users WHERE username = \""
                    "{username}\";')"
                ),
                after=(
                    "resp = await run_sql_query('SELECT * FROM users WHERE username = ?;'"
                    ", parameters=(username,))"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c17",
        project="realvuln-vulnerable-flask-app",
        path="app/app.py",
        symbol="pnf",
        target="ERROR:404",
        risk="template-source",
        predicate=(
            "Request URL is formatted into template source;fixed passes it as con"
            "text to a constant template."
        ),
        premises=(
            "404 handler;exposed template helper objects remain but no longer mak"
            "e request data template source."
        ),
        edits=(
            Edit(
                path="app/app.py",
                before="    <h3>%s</h3>\n    </body>\n    </html>\n    ''' % request.url",
                after="    <h3>{{ requested_url }}</h3>\n    </body>\n    </html>\n    '''",
                count=1,
            ),
            Edit(
                path="app/app.py",
                before=(
                    "return render_template_string(template, dir = dir, help = help, loca"
                    "ls = locals),404"
                ),
                after=(
                    "return render_template_string(template, requested_url=request.url, d"
                    "ir = dir, help = help, locals = locals),404"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c18",
        project="realvuln-vulnerable-flask-app",
        path="app/app.py",
        symbol="search_customer",
        target="POST:/search",
        risk="sql-construction",
        predicate=(
            "Search string is formatted into SQL before engine.execute;fixed uses"
            " SQLAlchemy text and bound parameters."
        ),
        premises=(
            "Authenticated path and an engine API version supporting execute are "
            "prerequisites;exception-template SSTI remains separate."
        ),
        edits=(
            Edit(
                path="app/app.py",
                before="from flask_sqlalchemy import SQLAlchemy",
                after="from flask_sqlalchemy import SQLAlchemy\nfrom sqlalchemy import text",
                count=1,
            ),
            Edit(
                path="app/app.py",
                before=(
                    'str_query = "SELECT first_name, last_name, username FROM customer WH'
                    "ERE username = '%s';\" % search_term"
                ),
                after=(
                    'str_query = text("SELECT first_name, last_name, username FROM custom'
                    'er WHERE username = :search;")'
                ),
                count=1,
            ),
            Edit(
                path="app/app.py",
                before="search_query = db.engine.execute(str_query)",
                after='search_query = db.engine.execute(str_query, {"search": search_term})',
                count=1,
            ),
        ),
    ),
    Case(
        id="c19",
        project="realvuln-vulnerable-tornado-app",
        path="server.py",
        symbol="ServerHandler.post",
        target="POST:/server.html",
        risk="shell-grammar",
        predicate=(
            "Request server text enters os.popen shell command;fixed passes it as"
            " one argv element after an option terminator."
        ),
        premises=(
            "Python2 source remains Python2;ping/OS runtime is not executed and o"
            "rdinary invalid hosts can still error."
        ),
        edits=(
            Edit(
                path="server.py",
                before="import os",
                after="import os\nimport subprocess",
                count=1,
            ),
            Edit(
                path="server.py",
                before="process = os.popen('ping -c 3 ' + server)",
                after=(
                    'process = subprocess.Popen(["ping", "-c", "3", "--", server], stdout'
                    "=subprocess.PIPE)"
                ),
                count=1,
            ),
            Edit(
                path="server.py",
                before="preprocessed = process.read()",
                after="preprocessed = process.communicate()[0]",
                count=1,
            ),
            Edit(
                path="server.py",
                before="process.close()",
                after="process.stdout.close()",
                count=1,
            ),
        ),
    ),
    Case(
        id="c20",
        project="realvuln-vulnerable-tornado-app",
        path="server.py",
        symbol="UsersHandler.post",
        target="POST:/login.html",
        risk="sql-construction",
        predicate=(
            "Login username/password concatenate into SQLite SQL;fixed sends both"
            " as cursor bind values."
        ),
        premises=(
            "Python2 source;plaintext password storage remains separate from SQL grammar injection."
        ),
        edits=(
            Edit(
                path="server.py",
                before=(
                    'cur.execute("SELECT * FROM Users WHERE User =\'" +\n                '
                    '        uname + "\' AND Password =\'" + pwd + "\'")'
                ),
                after=(
                    'cur.execute("SELECT * FROM Users WHERE User = ? AND Password = ?", ('
                    "uname, pwd))"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c21",
        project="realvuln-vulnerable-tornado-app",
        path="server.py",
        symbol="ContentHandler.get",
        target="GET:/read",
        risk="path-confinement",
        predicate=(
            "Request file is joined to read/ without confinement;fixed admits onl"
            "y one basename and rejects parent/alternate separators."
        ),
        premises=(
            "No symlink planting capability is assumed;server-side filesystem sym"
            "links are not proved safe globally."
        ),
        edits=(
            Edit(
                path="server.py",
                before=(
                    "        content = ''\n        read_file = io.open(\"read/\" + file_name, 'rb')"
                ),
                after=(
                    '        content = \'\'\n        if file_name in (".", "..") or "/" i'
                    'n file_name or "\\\\" in file_name:\n            raise tornado.web.H'
                    'TTPError(400)\n        read_file = io.open("read/" + file_name, \'rb'
                    "')"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c22",
        project="crapi-identity",
        path="src/main/java/com/crapi/controller/VehicleController.java",
        symbol="getLocationByCarId",
        target="GET:/identity/api/v2/vehicle/{carId}/location",
        risk="principal-binding",
        predicate=(
            "Location lookup has no caller-owner comparison;fixed threads request"
            " to existing userService and guards the owner id."
        ),
        premises=(
            "Assume the existing authenticated principal returned by UserService;"
            "other token or vehicle vulnerabilities remain separate."
        ),
        edits=(
            Edit(
                path="src/main/java/com/crapi/controller/VehicleController.java",
                before='getLocationByCarId(@PathVariable("carId") UUID carId)',
                after=(
                    'getLocationByCarId(@PathVariable("carId") UUID carId, HttpServletReq'
                    "uest request)"
                ),
                count=1,
            ),
            Edit(
                path="src/main/java/com/crapi/controller/VehicleController.java",
                before="vehicleService.getVehicleLocation(carId)",
                after="vehicleService.getVehicleLocation(carId, request)",
                count=1,
            ),
            Edit(
                path="src/main/java/com/crapi/service/VehicleService.java",
                before="getVehicleLocation(UUID carId);",
                after="getVehicleLocation(UUID carId, HttpServletRequest request);",
                count=1,
            ),
            Edit(
                path="src/main/java/com/crapi/service/Impl/VehicleServiceImpl.java",
                before="getVehicleLocation(UUID carId) {",
                after="getVehicleLocation(UUID carId, HttpServletRequest request) {",
                count=1,
            ),
            Edit(
                path="src/main/java/com/crapi/service/Impl/VehicleServiceImpl.java",
                before="if (vehicleDetails.getOwner() != null) {",
                after=(
                    "if (vehicleDetails.getOwner() != null) {\n          User user = user"
                    "Service.getUserFromToken(request);\n          if (user == null || !v"
                    "ehicleDetails.getOwner().getId().equals(user.getId())) {\n          "
                    "  return null;\n          }"
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c23",
        project="crapi-identity",
        path="src/main/java/com/crapi/controller/ProfileController.java",
        symbol="convertVideoEndPoint",
        target="GET:/identity/api/v2/user/videos/convert_video",
        risk="shell-grammar",
        predicate=(
            "Legacy conversion interpolates stored video name/params into bash -c"
            ";fixed permits only a shell-safe filename and the documented constan"
            "t h264 option string."
        ),
        premises=(
            "Legacy flag must be enabled and no x-forwarded-host;stored fields ar"
            "e caller-influenced by updateProfileVideo. Nonlegacy branch is disti"
            "nct."
        ),
        edits=(
            Edit(
                path="src/main/java/com/crapi/service/Impl/ProfileServiceImpl.java",
                before="            String conversionCommand =",
                after=(
                    '            if (!profileVideo.getVideo_name().matches("[A-Za-z0-9_.-'
                    ']+")\n                || !profileVideo.getConversion_params().equals'
                    '("-v codec h264")) {\n              return new CRAPIResponse(UserMes'
                    "sage.CONVERT_VIDEO_INTERNAL_ERROR, 500);\n            }\n           "
                    " String conversionCommand ="
                ),
                count=1,
            ),
        ),
    ),
    Case(
        id="c24",
        project="fastapi",
        path="fastapi-pg/routers/login.py",
        symbol="login",
        target="POST:/login",
        risk="failed-auth-session",
        predicate=(
            "Password check result does not gate session creation/cookie;fixed re"
            "turns failure before those side effects when check is false."
        ),
        premises=(
            "Existing username with nonnull stored password;TLS/CSRF and hash str"
            "ength are separate predicates."
        ),
        edits=(
            Edit(
                path="fastapi-pg/routers/login.py",
                before=(
                    "    is_valid = verify_user_password(password=req.password, password_"
                    "hash=user.password)\n    session_id"
                ),
                after=(
                    "    is_valid = verify_user_password(password=req.password, password_"
                    "hash=user.password)\n    if not is_valid:\n        return LoginRespo"
                    "nse(success=False)\n    session_id"
                ),
                count=1,
            ),
        ),
    ),
]
