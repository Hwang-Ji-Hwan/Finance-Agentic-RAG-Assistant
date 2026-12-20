from pathlib import Path
import csv

def load_sources(csv_path: Path) -> list[dict]: 
    """ CSV에서 금융 문서를 메타데이터를 읽음"""

    # 파일이 존재하는지 확인
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")
    
    sources = []

    # CSV 파일을 읽기모드로 연다.
    # newline='' 옵션은 CSV 파일의 줄바꿈 문제를 방지하기 위해 사용된다.
    with csv_path.open("r", newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)

        # CSV 파일의 각 행을 딕셔너리로 읽어와 source 리스트에 추가
        for row in reader:
            
            # row에서 page_count 값을 가져옴
            # 현재 문자열이므로 int()로 변환, 변환값은 다시 page_count에 저장
            row['page_count'] = int(row['page_count'])

            # 현재 행을 source 리스트에 추가 
            sources.append(row)
        
        return sources
    
if __name__ == "__main__":

    # 현재 Python 파일을 기준으로 프로젝트 루트 경로를 찾는다.
    project_root = Path(__file__).resolve().parents[3]

    # sources.csv 파일의 경로를 생성한다.
    csv_path = project_root / "data" / "sources.csv"

    # 직접 구현한 함수를 호출한다.
    sources = load_sources(csv_path)

    # 읽어온 문서 개수를 출력한다.
    print(f"전체 문서 개수: {len(sources)}")

    # 각 문서의 정보를 출력한다.
    for source in sources:
        print("-" * 40)
        print(f"문서 ID: {source['document_id']}")
        print(f"문서명: {source['title']}")
        print(f"발행기관: {source['publisher']}")
        print(f"페이지 수: {source['page_count']}")
        print(f"페이지 타입: {type(source['page_count'])}")
