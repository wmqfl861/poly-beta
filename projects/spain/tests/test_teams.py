import pytest

from lpoly.teams import TeamRegistry

CASES = {
    "Club Atlético de Madrid": "Atletico Madrid",
    "Ath Madrid": "Atletico Madrid",
    "RCD Espanyol de Barcelona": "Espanyol",
    "Espanol": "Espanyol",
    "Real Sociedad de Fútbol": "Real Sociedad",
    "Real Sociedad B": "Real Sociedad B",
    "Celta Fortuna": "Celta B",
    "RC Celta de Vigo": "Celta Vigo",
    "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Madrid CF": "Real Madrid",
    "Real Racing Club de Santander": "Racing Santander",
    "RC Deportivo de La Coruña": "Deportivo La Coruna",
    "Racing Club Ferrol": "Racing Ferrol",
    "Sporting de Gijón": "Sporting Gijon",
    "Sp Gijon": "Sporting Gijon",
    "UD Almería": "Almeria",
    "FC Andorra": "Andorra",
    "Deportivo Alavés": "Alaves",
    "Athletic Bilbao": "Athletic Club",
    "Villarreal CF B": "Villarreal B",
    "Málaga CF": "Malaga",
    "AD Ceuta FC": "Ceuta",
    "Cultural y Deportiva Leonesa": "Cultural Leonesa",
}


@pytest.mark.parametrize("raw,canon", list(CASES.items()))
def test_aliases(raw, canon):
    reg = TeamRegistry()
    assert reg.canon(raw) == canon


def test_unknown_is_none():
    reg = TeamRegistry()
    assert reg.canon("Manchester United") is None


def test_find_in_text():
    reg = TeamRegistry()
    text = "El Real Betis recibe al Sevilla FC en el derbi; Isco es duda."
    assert set(reg.find_in_text(text, ["Real Betis", "Sevilla", "Valencia"])) == {"Real Betis", "Sevilla"}
