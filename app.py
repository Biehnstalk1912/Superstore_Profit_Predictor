from flask import Flask, render_template
from flask_nav3 import Nav
from flask_nav3.elements import Navbar, View

app = Flask(__name__)
nav = Nav()

nav.register_element('top', Navbar(
    'MySite',
    View('Home', 'return_index')
))
nav.init_app(app) 
@app.route('/')
def return_index():
    return render_template('index.html')
if __name__ == '__main__':
    app.run(debug=True)
